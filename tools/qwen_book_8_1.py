"""8.1 固定 Qwen 分词器的全样本掩码检查，以及有条件的 FSDP2 全参数短训。
本地分词检查：python3 tools/qwen_book_8_1.py /path/to/tokenizer mask.json
分词目录需含 Qwen2.5-7B-Instruct 固定版本 a09a35458c702b33eeacc393d103063234e8bc28
的 tokenizer.json、tokenizer_config.json 和 config.json。最后一份用于核算参数量。
八卡短训：torchrun --standalone --nproc-per-node=8 tools/qwen_book_8_1.py /path/to/tokenizer new-folder --train /path/to/base
不要把训练开关加到仅核对分词的命令。基座目录需为 Qwen/Qwen2.5-7B d149729398750b98c0af14eb82c78cfe92750796。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from train_book_8_1 import splits, messages


def load_tokenizer(folder):
    for f, digest in {
        "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    }.items():
        if not (folder/f).is_file() or hashlib.sha256((folder/f).read_bytes()).hexdigest() != digest:
            raise ValueError(f"分词目录缺少 {f} 或与本章固定版本不符，请核对三份文件")
    t = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    assert t.eos_token_id == 151645 and t.pad_token_id == 151643
    return t


def encode(t, turns):
    # 限本例的纯文本、显式 system 及交替 user/assistant，不接受嵌套特殊标记。
    assert turns[0]["role"] == "system" and len(turns)%2 == 1
    assert all(m["role"] == ("user" if i%2 else "assistant") for i,m in enumerate(turns) if i)
    assert all("<|" not in m["content"] for m in turns)

    def render(turns, start):
        return t.apply_chat_template(turns, tokenize=True, add_generation_prompt=start,
                                     return_dict=False)

    ids = render(turns,False)
    labels = [-100]*len(ids)
    for i in range(2,len(turns),2):
        before = render(turns[:i],True)
        through = render(turns[:i+1],False)
        assert through[:len(before)] == before and ids[:len(through)] == through
        start = len(before)
        stop = through.index(t.eos_token_id,start)
        assert t.decode(ids[start:stop]) == turns[i]["content"]
        labels[start:stop+1] = ids[start:stop+1]
    assert len(ids) <= 128 and labels[0] == -100 and any(y != -100 for y in labels)
    return ids,labels


def check(t, rows, token_dir):
    pair = messages("D",2,1,0,0)
    multi = pair+messages("D",2,1,1,0)[1:]
    audit = dict(torch=str(torch.__version__), transformers=transformers.__version__)
    for key, turns in [("one",pair),("two",multi)]:
        ids,labels = encode(t,turns)
        positions = [i for i,v in enumerate(labels) if v!=-100]
        audit[key] = dict(rendered=t.decode(ids), ids=ids, label_positions=positions,
                          logits_positions=[i-1 for i in positions],
                          pieces=[t.decode([ids[i]]) for i in positions])
    lengths = [len(x) for x,_ in rows]
    counts = [sum(v!=-100 for v in y) for _,y in rows]
    audit.update(rows=len(rows), total_tokens=sum(lengths), scored=sum(counts),
                 min_length=min(lengths), max_length=max(lengths),
                 target_counts={str(i):counts.count(i) for i in sorted(set(counts))})
    cfg = AutoConfig.from_pretrained(token_dir,local_files_only=True)
    with torch.device("meta"):
        audit["model_parameters"] = sum(p.numel() for p in AutoModelForCausalLM.from_config(cfg).parameters())
    return audit


@torch.no_grad()
def evaluate(m, t, device):
    """单卡和八卡共用。让所有 rank 做相同次数的前向，补齐行不给分。"""
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    m.eval()
    test = splits()[2]
    counts = torch.zeros(6, dtype=torch.long, device=device)
    for i in range(rank,len(test)+(-len(test))%world,world):
        ids,labels = encode(t,test[i%len(test)])
        expect = [y for y in labels if y!=-100]
        assert len(expect)<=4
        start = next(j for j,y in enumerate(labels) if y!=-100)
        prompt = torch.tensor([ids[:start]],device=device)
        for _ in range(4):
            step = m(input_ids=prompt).logits[:,-1].argmax(-1,keepdim=True)
            prompt = torch.cat([prompt,step],dim=1)
        if i<len(test):
            counts[5]+=1
            counts[(i//2)%5]+=int(prompt[0,start:start+len(expect)].tolist()==expect)
    if world>1:
        dist.all_reduce(counts)
    result = counts.tolist()
    assert result[5]==500
    return dict(total=result[5], exact=sum(result[:5]), by_task=result[:5])


def train(t, path, out, token_dir):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        assert dist.get_world_size()==8
        assert not out.exists(), "Use a new destination"
        dist.barrier()
        torch.manual_seed(81)
        assert hashlib.sha256((path/"tokenizer.json").read_bytes()).hexdigest() == hashlib.sha256(
            (token_dir/"tokenizer.json").read_bytes()).hexdigest()
        # 各进程先在主机内存读一份 FP32 主权重，注意整机内存预算。
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True,
                                                use_safetensors=True, attn_implementation="sdpa")
        assert all(p.requires_grad for p in m.parameters())
        m.config.use_cache = False
        m.config.eos_token_id = t.eos_token_id
        m.generation_config.eos_token_id = t.eos_token_id
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        mesh = init_device_mesh("cuda",(8,))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for block in m.model.layers:
            fully_shard(block, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        fully_shard(m, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-5, foreach=False, weight_decay=.01)
        rows = splits()[0]
        random.Random(81).shuffle(rows)
        device = torch.device("cuda",rank)
        torch.cuda.reset_peak_memory_stats(device)
        for step,turns in enumerate(rows[dist.get_rank()::8],1):
            x, y = encode(t,turns)
            inputs = torch.tensor([x],device=device)
            targets = torch.tensor(y[1:],device=device)
            count = (targets!=-100).sum()
            dist.all_reduce(count)
            opt.zero_grad(set_to_none=True)
            logits = m(input_ids=inputs).logits[0,:-1].float()
            raw = torch.nn.functional.cross_entropy(logits,targets,reduction="sum",ignore_index=-100)
            (raw*(8/count.float())).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%25==0:
                total = raw.detach()
                dist.all_reduce(total)
                if dist.get_rank()==0:
                    print("step",step,"loss",(total/count).item(),"targets",count.item(),flush=True)
        stats = torch.tensor([torch.cuda.max_memory_allocated(device),
                              torch.cuda.max_memory_reserved(device)],device=device)
        dist.all_reduce(stats,op=dist.ReduceOp.MAX)
        report = dict(peak_bytes=stats.tolist(),test=evaluate(m,t,device))
        model,optimizer=get_state_dict(m,opt)
        dcp.save({"model":model,"optimizer":optimizer},checkpoint_id=out)
        if dist.get_rank()==0:
            print(report,flush=True)
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
            t.save_pretrained(out/"assets")
            m.config.save_pretrained(out/"assets")
            m.generation_config.save_pretrained(out/"assets")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--train",type=Path)
    args = parser.parse_args()
    token_dir = args.tokenizer
    tok = load_tokenizer(token_dir)
    if args.train:
        train(tok,args.train,args.output,token_dir)
    else:
        torch.set_num_threads(1)
        rows = [encode(tok,m) for m in splits()[0]]
        result = check(tok,rows,token_dir)
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print(result)
