#!/usr/bin/env python3
"""python tools/make_figs_5_1.py gpt2

OpenAI GPT-2 small 的权重计数与前向复核。模型文件独立下载。
https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e
只读校验过的 JSON 和 safetensors，不执行外部模型代码。
"""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from math import prod, sqrt
from pathlib import Path

import tokenizers
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
SHA = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}


def parameters(config, folder):
    d = config.n_embd
    n = config.n_layer
    v = config.vocab_size
    c = config.n_positions
    assert (d,n,v,c,config.n_head) == (768,12,50257,1024,12)
    counted = Counter()
    tensors = {}
    with safe_open(folder/"model.safetensors", framework="pt", device="cpu") as f:
        saved = len(f.keys())
        for name in f.keys():
            x = f.get_tensor(name)
            if name.endswith(".attn.bias"):
                assert x.shape == (1,1,c,c)
                assert torch.equal(x, torch.ones_like(x).tril())
                counted["mask"] += x.numel()
                continue
            tensors[name] = x
            if name.startswith("h."):
                kind = name.split(".")[2]
            else:
                kind = name.split(".")[0]
            counted[kind] += x.numel()
    assert counted == Counter(mask=n*c*c, wte=d*v, wpe=c*d, ln_f=2*d, ln_1=2*n*d,
                               ln_2=2*n*d, attn=n*(4*d*d+4*d), mlp=n*(8*d*d+5*d))
    return tensors, dict(saved_tensors=saved, parameter_tensors=len(tensors),
                         all_elements=counted.total(), parameters=counted.total()-counted["mask"],
                         groups=dict(counted))


def manual(x, weights, config):
    d, h = config.n_embd, config.n_head
    b, t = x.shape
    features = weights["wte.weight"][x] + weights["wpe.weight"][:t]
    shapes = {"input": list(x.shape), "features": list(features.shape)}
    visible = torch.ones(t,t,dtype=torch.bool).tril()

    def norm(y, prefix):
        return F.layer_norm(y, (d,), weights[prefix+".weight"], weights[prefix+".bias"],
                            config.layer_norm_epsilon)

    def affine(y, prefix):
        # 这个检查点里的 Conv1D 权重按输入维、输出维排列。
        return torch.addmm(weights[prefix+".bias"], y.reshape(-1,y.shape[-1]),
                           weights[prefix+".weight"]).reshape(b,t,-1)

    for i in range(config.n_layer):
        name = f"h.{i}."
        z = norm(features, name+"ln_1")
        joined = affine(z,name+"attn.c_attn")
        q,k,v = [u.reshape(b,t,h,d//h).transpose(1,2) for u in joined.split(d,dim=-1)]
        scores = q@k.transpose(-1,-2)/sqrt(d//h)
        prob = torch.softmax(scores.masked_fill(~visible, float("-inf")),dim=-1)
        merged = (prob@v).transpose(1,2).reshape(b,t,d)
        features = features + affine(merged,name+"attn.c_proj")
        z = norm(features, name+"ln_2")
        wider = affine(z, name+"mlp.c_fc")
        act = F.gelu(wider, approximate="tanh")
        features = features + affine(act, name+"mlp.c_proj")
        if i == 0:
            shapes.update(qkv=list(joined.shape), q=list(q.shape), attention=list(scores.shape),
                          ffn=list(wider.shape), block=list(features.shape))
    logits = norm(features,"ln_f") @ weights["wte.weight"].T
    shapes["logits"] = list(logits.shape)
    return logits, shapes


def llama_check():
    config = LlamaConfig(vocab_size=32000, hidden_size=4096, intermediate_size=11008,
                         num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=32,
                         tie_word_embeddings=False, attention_bias=False, mlp_bias=False)
    with torch.device("meta"):
        llama = LlamaForCausalLM(config)
    counted = sum(prod(p.shape) for p in llama.parameters())
    d = config.hidden_size
    expected = (2*d*config.vocab_size+d+config.num_hidden_layers*(
        4*d*d + 3*d*config.intermediate_size + 2*d))
    assert counted == expected
    return counted


@torch.inference_mode()
def audit(folder):
    for name,digest in SHA.items():
        with (folder/name).open("rb") as f:
            if file_digest(f,"sha256").hexdigest() != digest:
                raise ValueError(f"输入文件校验不符 {name}")
    cfg = GPT2Config.from_json_file(folder/"config.json")
    cfg._attn_implementation = "eager"
    tokenizer = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    ids = torch.tensor([tokenizer.encode(s).ids for s in ["A B C D", "A B C E"]])
    weights, result = parameters(cfg,folder)
    # 向标准实现载入相同的 148 个参数张量，固定掩码由标准实现自己生成。
    model = GPT2LMHeadModel(cfg).eval()
    model.transformer.load_state_dict(weights, strict=True)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    assert sum(p.numel() for p in model.parameters()) == result["parameters"]
    expected = model(ids,use_cache=False).logits
    logits, shapes = manual(ids,weights,cfg)
    error = float((logits-expected).abs().max())
    assert error < 0.001, error
    change = (expected[0]-expected[1]).abs().amax(-1)
    assert change[:3].max() < 0.001 and change[3] > 0.001
    top = []
    for row in expected[:,-1,:]:
        p = row.softmax(-1)
        j = int(p.argmax())
        top.append({"id": j, "text": tokenizer.decode([j]), "probability": round(float(p[j]),6)})
    result.update(ids=ids.tolist(), shapes=shapes, final_top=top, max_difference=error,
                  by_position=change.tolist(), llama_meta_parameters=llama_check())
    return result


def diagrams():
    out = ROOT / "content/book/5-1/figs"
    out.mkdir(exist_ok=True, parents=True)
    parts = []

    def label(x,y,text,bold=False):
        cls = "tc tb" if bold else "tc"
        parts.append(f'<text class="{cls}" x="{x}" y="{y}" style="font-size:31px">{text}</text>')

    def box(x,y,w,text,css="cb"):
        parts.append(f'<rect class="{css}" x="{x-w/2}" y="{y-29}" width="{w}" height="58" rx="9"/>')
        label(x,y+10,text)

    def flow(path):
        parts.append(f'<path class="ln" d="{path}" style="stroke-width:2.5"/>')

    def down(x,start,end):
        flow(f"M{x} {start}V{end}m-7 -9l7 9 7 -9")

    def save(name,height,description):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 '
               f'{height}" role="img" aria-label="{description}" style="min-width:0">'
               + "".join(parts) + '</svg>\n')
        (out / (name+".svg")).write_text(svg,encoding="utf-8")
        parts.clear()

    label(158,40,"编码器",True)
    label(540,40,"解码器",True)
    box(158,96,270,"源文与位置")
    box(540,96,306,"右移译文与位置","cw")
    down(158,125,174)
    down(540,125,174)
    box(158,205,260,"自注意力")
    box(540,205,292,"掩码自注意力","cw")
    down(158,234,278)
    down(540,234,278)
    box(158,310,260,"逐位置前馈")
    box(540,310,292,"交叉注意力","cw")
    down(158,339,414)
    down(540,339,383)
    box(158,446,260,"源文各行","ca")
    box(540,415,292,"逐位置前馈","cw")
    flow("M288 446H347V310H392m-11 -7l11 7 -11 7")
    for x,w,h in ((12,292,193),(375,330,294)):
        parts.append(f'<rect class="lnd" x="{x}" y="158" width="{w}" height="{h}" rx="12"/>')
    label(158,539,"虚线内各自重复")
    down(540,444,497)
    box(540,529,292,"下一词得分","ca")
    save("translation",578,"源文先经编码器，右侧解码器用交叉注意力读取源文各行。")

    label(360,39,"GPT-2 的一个块",True)
    box(360,91,497,"输入  [2, 4, 768]")
    down(360,120,154)
    box(360,187,497,"层归一化 → 因果注意力","cw")
    down(360,216,249)
    box(360,281,497,"相加  [2, 4, 768]","ca")
    flow("M112 91H57V281H110m-10 -7l10 7 -10 7")
    down(360,310,344)
    box(360,376,497,"层归一化 → 逐位置前馈","cw")
    down(360,405,438)
    box(360,470,497,"相加  [2, 4, 768]","ca")
    flow("M608 281H663V470H610m10 -7l-10 7 10 7")
    down(360,499,535)
    label(360,576,"交给下一块或末尾的层归一化")
    save("residual",598,"两条残差路径分别跨过注意力和前馈网络。输入和输出形状一致。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    result = audit(parser.parse_args().folder)
    diagrams()
    print(result)
    folder = ROOT / "docs/experiments/5-1"
    folder.mkdir(exist_ok=True, parents=True)
    (folder/"counts.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
