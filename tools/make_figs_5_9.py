#!/usr/bin/env python3
"""第 5.9 章。python tools/make_figs_5_9.py --output 临时目录 [--config-dir 已下载配置目录]。
只读取配置 JSON，不执行模型库中的脚本，不下载权重。--plot 只使用保存的实验记录。
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "bert-base-uncased": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
        "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20"),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"),
    "t5-base": ("google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
        "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
    "Qwen2.5-7B": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796",
        "267ce68584c5f24c3b267d934db2de68dd21d1ca677fb78ed809eb60067f7642"),
    "DeepSeek-V3": ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb",
        "cbf0b95dc614de208a109bb5fd4e7eed11385e9c68411d2c17db5319443035d9"),
}


def read_configs(files, folder):
    records = {}
    for name,(repo,revision,digest) in files.items():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
        if folder:
            raw = (folder/(name+".json")).read_bytes()
        else:
            raw = subprocess.check_output(["curl","--retry","2","--max-time","40","-fsSL",url])
        if sha256(raw).hexdigest()!=digest:
            raise ValueError(f"{name} 配置摘要不一致")
        records[name] = json.loads(raw)
    return records


def summarize(c):
    b,g,t,q,d = [c[key] for key in ("bert-base-uncased","gpt2","t5-base","Qwen2.5-7B","DeepSeek-V3")]
    def standard(cfg):
        return [cfg["num_hidden_layers"],cfg["hidden_size"],cfg["num_attention_heads"],
                cfg.get("num_key_value_heads",cfg["num_attention_heads"]),
                cfg["vocab_size"],cfg["max_position_embeddings"]]
    return dict(bert=standard(b),gpt2=[g["n_layer"],g["n_embd"],g["n_head"],g["n_head"],g["vocab_size"],g["n_positions"]],
                t5=[t["num_layers"],t.get("num_decoder_layers",t["num_layers"]),t["d_model"],
                    t["num_heads"],t["d_kv"],t["vocab_size"],t["n_positions"]],
                qwen=standard(q),deepseek=[*standard(d)[:3],d["kv_lora_rank"],d["qk_rope_head_dim"],
                                           d["vocab_size"],d["max_position_embeddings"]])


def experiment():
    import torch
    import transformers
    from transformers import BertConfig,BertModel,GPT2Config,GPT2Model,T5Config,T5Model
    torch.set_num_threads(1)
    torch.manual_seed(59)
    torch.use_deterministic_algorithms(True)
    # 三个全新微型模型。只比较同一模型改动输入前后的变化，绝不跨模型相减。
    cases = [
        (BertConfig(vocab_size=32,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64),BertModel),
        (GPT2Config(vocab_size=32,n_embd=32,n_head=4,n_layer=2,n_positions=16,bos_token_id=None,eos_token_id=None),GPT2Model),
        (T5Config(vocab_size=32,d_model=32,d_kv=8,d_ff=64,num_layers=2,num_decoder_layers=2,num_heads=4),T5Model),
    ]
    a,b,c = torch.tensor([[1,2,3,4]]),torch.tensor([[1,2,3,5]]),torch.tensor([[0,6,7]])
    rows={}
    with torch.inference_mode():
        for cfg, cls in cases:
            cfg._attn_implementation = "eager"
            m = cls(cfg).eval()
            def run(src,tgt):
                if cls == T5Model:
                    return m(input_ids=src,decoder_input_ids=tgt,use_cache=False).last_hidden_state
                return m(input_ids=src).last_hidden_state
            def diff(src,tgt):
                d = (run(a,c)-run(src,tgt)).abs().amax(-1)
                return d[0].tolist()
            rows[cls.__name__] = diff(b,c)
            if cls==T5Model:
                rows["decoder_only_change"] = diff(a,torch.tensor([[0,6,8]]))
    assert min(rows["BertModel"] + rows["T5Model"])>0
    for name in ("GPT2Model","decoder_only_change"):
        assert max(rows[name][:-1])==0 and rows[name][-1]>0
    return dict(torch=str(torch.__version__),transformers=transformers.__version__,changes=rows)


def plot(data,path):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 465" role="img" '
           'aria-label="改动末格时，双向编码器所有位置的表示改变，因果模型只有末格改变。" style="min-width:0">']
    def text(x,y,label):
        svg.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:30px">{label}</text>')
    text(360,43,"改动一个位置后，哪些输出变了？")
    for j,(key,label) in enumerate([("BertModel","改 BERT 输入"),("GPT2Model","改 GPT-2 输入"),
                                    ("T5Model","改 T5 原文"),("decoder_only_change","改 T5 已写部分")]):
        y=104+77*j
        text(152,y+10,label)
        for i,v in enumerate(data["changes"][key]):
            x=306+97*i
            color = "ca" if v>0 else "c0"
            svg.append(f'<rect x="{x}" y="{y-28}" width="86" height="56" class="{color}"/>')
            text(x+43,y+10,"变" if v>0 else "同")
    text(360,430,"上两行比较四格，下两行比较译文三格")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(svg)+"</svg>\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir",type=Path)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--plot",action="store_true")
    args=p.parse_args()
    path=args.output/"docs/experiments/5-9/visibility.json"
    if not args.plot:
        data=experiment()
        data["configs"]=summarize(read_configs(CONFIGS,args.config_dir))
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data,indent=2)+"\n")
    plot(json.loads(path.read_text()),args.output/"content/book/5-9/figs/visible.svg")
