"""8.2 单卡 QLoRA 条件复现，以及不需要 GPU 的 PEFT 小模型自检。
python3.12 tools/qlora_book_8_2.py qwen-chat new-path
python3.12 tools/qlora_book_8_2.py qwen-chat new-path --train qwen-base
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
import peft
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
import transformers
from transformers import AutoModelForCausalLM, Qwen2Config, BitsAndBytesConfig
from qwen_book_8_1 import encode, evaluate, load_tokenizer
from train_book_8_1 import splits


def adapt(m, r):
    cfg = LoraConfig(r=r, lora_alpha=2*r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj","k_proj","v_proj","o_proj",
                                     "gate_proj","up_proj","down_proj"])
    m = get_peft_model(m,cfg)
    for name,p in m.named_parameters():
        if p.requires_grad:
            assert "lora_" in name
    return m


def step(model,opt,batch,params,device):
    count = sum(sum(v!=-100 for v in y[1:]) for x,y in batch)
    opt.zero_grad(set_to_none=True)
    loss = torch.zeros((), device=device)
    for x,y in batch:
        inputs = torch.tensor([x],device=device)
        targets = torch.tensor(y[1:],device=device)
        logits = model(input_ids=inputs).logits[0,:-1].float()
        value = F.cross_entropy(logits,targets,reduction="sum",ignore_index=-100)/count
        loss += value.detach()
        value.backward()
    torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
    opt.step()
    return loss.item(),count


def prepared(t):
    rows = splits()[0]
    random.Random(81).shuffle(rows)
    return [encode(t,r) for r in rows]


def test_cpu(t,token_dir):
    torch.set_num_threads(1)
    torch.manual_seed(81)
    cfg = Qwen2Config(hidden_size=32,intermediate_size=64,num_attention_heads=4,num_key_value_heads=2,
                      num_hidden_layers=2,vocab_size=152064,tie_word_embeddings=False,
                      use_cache=False,eos_token_id=t.eos_token_id)
    def fresh():
        torch.manual_seed(81)
        return AutoModelForCausalLM.from_config(cfg)

    batch = prepared(t)[:8]
    x = torch.tensor([batch[0][0]])
    base = fresh()
    with torch.no_grad():
        y = base.eval()(input_ids=x).logits[:,-1].clone()
    model = adapt(base,4)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.002)
    with torch.no_grad():
        err = (model.eval()(input_ids=x).logits[:,-1]-y).abs().max().item()
        assert err==0
    loss,count = step(model.train(),opt,batch,params,"cpu")
    with torch.no_grad(), TemporaryDirectory() as tmp:
        model.save_pretrained(tmp,save_embedding_layers=False)
        after = model.eval()(input_ids=x).logits[:,-1]
        restored = PeftModel.from_pretrained(fresh(),tmp).eval()(input_ids=x).logits[:,-1]
        diff = (restored-after).abs().max().item()
        assert diff<1e-5
        assert (after-y).abs().max()>0
    big = transformers.AutoConfig.from_pretrained(token_dir,local_files_only=True)
    with torch.device("meta"):
        tagged = adapt(AutoModelForCausalLM.from_config(big),8)
    n = sum(p.numel() for p in tagged.parameters() if p.requires_grad)
    assert n == 20185088
    return dict(peft=peft.__version__,torch=str(torch.__version__),transformers=transformers.__version__,
                qwen7b_meta_trainable=n,
                trainable=sum(p.numel() for p in params),targets=count,loss=loss,
                initial_diff=err,change=(after-y).abs().max().item(),reload_diff=diff)


def train(t,token_dir,path,out,lr):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    import bitsandbytes as bnb
    assert hashlib.sha256((path/"tokenizer.json").read_bytes()).hexdigest() == hashlib.sha256(
        (token_dir/"tokenizer.json").read_bytes()).hexdigest()
    device = torch.device("cuda",0)
    torch.manual_seed(81)
    rows = prepared(t)
    q = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, use_safetensors=True,
              dtype=torch.bfloat16, attn_implementation="sdpa",device_map={"":0},quantization_config=q)
    base.config.use_cache=False
    base.config.eos_token_id=t.eos_token_id
    base.generation_config.eos_token_id=t.eos_token_id
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant":False})
    model = adapt(base,8).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW32bit(params, lr=lr,weight_decay=.01)
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(0,len(rows),8):
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            loss,count = step(model,opt,rows[i:i+8],params,device)
        j=i//8+1
        if j==1 or j%25==0:
            print("step",j,"loss",loss,"targets",count,flush=True)
    peak = [torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)]
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        scores = evaluate(model,t,device)
    model.save_pretrained(out/"adapter",save_embedding_layers=False)
    t.save_pretrained(out/"assets")
    model.generation_config.save_pretrained(out/"assets")
    return dict(lr=lr,peak_bytes=peak,trainable=sum(p.numel() for p in params),test=scores,
                bnb=bnb.__version__,peft=peft.__version__,torch=str(torch.__version__),
                transformers=transformers.__version__)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--train",type=Path)
    parser.add_argument("--lr",type=float,default=1e-4)
    args=parser.parse_args()
    assert not args.output.exists()
    tok=load_tokenizer(args.tokenizer)
    if args.train:
        args.output.mkdir(parents=True)
        result=train(tok,args.tokenizer,args.train,args.output,args.lr)
        dest=args.output/"report.json"
    else:
        result=test_cpu(tok,args.tokenizer)
        dest=args.output
    dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result)
