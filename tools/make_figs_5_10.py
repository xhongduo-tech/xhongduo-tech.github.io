#!/usr/bin/env python3
"""5.10 的缓存估算和算例验证。仅按字段计算逻辑数据量，不测量 GPU 峰值或时延。"""
import argparse
from collections import Counter
import json
from pathlib import Path
from make_figs_5_9 import read_configs

ROOT=Path(__file__).resolve().parents[1]
CONFIGS = {
    "DeepSeek-V4-Flash": ("deepseek-ai/DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1",
        "b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818"),
    "Qwen3.8-2.4T-A95B": ("Qwen/Qwen3.8-2.4T-A95B", "4f885e51d6bbfee5866446d56d3f96f336c39723",
        "4e3819548967e319ab435d044a3a331dbe3b078590ce822e9d74b79430533987"),
    "gemma-4-31B-it": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1"),
    "Kimi-K3": ("moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b",
        "9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213"),
    "MiMo-V2.5": ("XiaomiMiMo/MiMo-V2.5", "e810e497e21470fcaa726f403ecbf2c369cddb13",
        "292a60e74ae9a6d53422b31b21468ce2111c0ab3f7f7a4f4e9c7cd5133b96587"),
    "Qwen3.8-Flash-Next": ("Qwen/Qwen3.8-Flash-Next", "812d96e10a0dd82b69d749e68693698cf6c36daa",
        "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b"),
    "NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16", "b4cc202094ea3644bc4461c9fe58ec8b6a3695eb",
        "5ea94eb28f56e51f0ba4bbcffa1ad3a3d93afc27a1bc73a3681251c11a1347da"),
}


def budget(configs,t):
    # DeepSeek-V4-Flash，原始 128 格的局部窗口，压缩条目和索引。只数主干。
    v=configs["DeepSeek-V4-Flash"]
    depth=v["num_hidden_layers"]
    ratios=v["compress_ratios"][:depth]
    assert Counter(ratios)=={0:2,4:21,128:20}
    width=v["head_dim"]
    rotary=v["qk_rope_head_dim"]
    packed=width+rotary  # 非旋转 FP8，旋转 BF16；共享 KV
    local=min(v["sliding_window"],t)*depth
    csa=ratios.count(4)*(t//4)
    hca=ratios.count(128)*(t//128)
    ds=dict(window=local*packed, csa=csa*packed, hca=hca*packed,
            index=csa*v["index_head_dim"]//2)
    # Qwen3.8。递归状态 FP32，另留卷积所需的最少历史，卷积和 GQA KV 均 BF16。
    q=configs["Qwen3.8-2.4T-A95B"]
    types=Counter(q["layer_types"])
    assert types=={"linear_attention":69,"full_attention":23}
    lin=types["linear_attention"]
    hk,hv=q["linear_num_key_heads"],q["linear_num_value_heads"]
    k,vv=q["linear_key_head_dim"],q["linear_value_head_dim"]
    qw=dict(full=types["full_attention"]*2*q["num_key_value_heads"]*q["head_dim"]*t*2,
            matrix=lin*hv*k*vv*4, conv=lin*(q["linear_conv_kernel_dim"]-1)*(2*hk*k+hv*vv)*2)
    # Gemma 4 的全局层共用原投影，但更新缓存时已经分别做过归一化和位置处理。
    g=configs["gemma-4-31B-it"]["text_config"]
    types=Counter(g["layer_types"])
    assert types=={"sliding_attention":50,"full_attention":10} and g["num_kv_shared_layers"]==0
    ge=dict(full=types["full_attention"]*2*g["num_global_key_value_heads"]*g["global_head_dim"]*t*2,
            local=types["sliding_attention"]*2*g["num_key_value_heads"]*g["head_dim"]*min(t,g["sliding_window"])*2)
    return {name:dict(parts=parts,total_bytes=sum(parts.values()),within_config=t<=cfg["max_position_embeddings"])
            for name,parts,cfg in [("V4-Flash",ds,v),("Qwen3.8",qw,q),("Gemma4",ge,g)]}


def routes(t):
    # 四层同宽的简化单头模型。计算一次解码需要读的历史字节，不含写、权重和读取复用。
    pair=2*64*2
    return dict(sparse=4*(8*t+pair*min(256,t)),
                recurrent=3*64*64*4+pair*t,
                window=3*pair*min(512,t)+pair*t)


def toy():
    # 用八个正交书号做两次写入，验证循环与块式计算线性更新的等价性。
    import numpy as np
    rng=np.random.default_rng(510)
    ids=np.tile(np.arange(8),2)
    values=rng.integers(1,10,size=(16,2))
    states=[]
    s=np.zeros((8,2))
    transformed=[]
    for i,v in zip(ids,values,strict=True):
        k=np.eye(8)[:,i]
        a=.875*(np.eye(8)-.5*np.outer(k,k))
        b=.5*np.outer(k,v)
        s=.875*s
        s+=.5*np.outer(k,v-k@s)
        states.append(s.copy())
        transformed.append((a,b))
    combined=[]
    for start in range(0,16,4):
        a,b=np.eye(8),np.zeros((8,2))
        for aa,bb in transformed[start:start+4]:
            a,b=aa@a,aa@b+bb
        combined.append((a,b))
    s=np.zeros_like(s)
    errors=[]
    for i,(a,b) in enumerate(combined):
        s=a@s+b
        errors.append(float(np.abs(s-states[i*4+3]).max()))
    assert max(errors)<1e-12
    # 同样的衰减系数，比较在不同精度下反复写回的结果。
    out={}
    for dtype in (np.float16,np.float32,np.float64):
        s=dtype(1)
        for _ in range(4096):
            s=dtype(s*dtype(.9999))
        out[dtype.__name__]=float(s)
    return dict(seed=510,errors=errors,decay=out,numpy=np.__version__)


def inspect(c):
    k=c["Kimi-K3"]["text_config"]["linear_attn_config"]
    q=c["Qwen3.8-Flash-Next"]["text_config"]
    mimo=c["MiMo-V2.5"]
    mimo=mimo.get("text_config",mimo)
    n=c["NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16"]
    return dict(kimi=[len(k["kda_layers"]),len(k["full_attn_layers"]),k["full_attn_layers"][-2:]],
                mimo=Counter(mimo["hybrid_layer_pattern"]),nemotron=Counter(n["hybrid_override_pattern"]),
                memory={k:q[k] for k in ["ngram_size","ngram_vocab_size_base","ple_embed_dim","ple_layer_ids","heads_per_ngram"]})


def plot(data,path):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 510" style="min-width:0" role="img" '
         'aria-label="教学模型中每次解码需要读取的历史数据，三个方案都保留了随长度增长的一项。">']
    def label(x,y,t):
        svg.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:29px">{t}</text>')
    label(360,38,"四层合计，每步历史读取量（MiB）")
    for i in range(6):
        y=374-60*i
        label(36,y+10,i)
        svg.append(f'<path d="M79 {y} H663" class="axis"/>')
    for i,t in enumerate(data["routes"]):
        label(79+146*i,422,str(int(t)//1024)+"K")
    for i,(key,title,color) in enumerate([("sparse","稀疏","ca"),("recurrent","递推混合","cb"),("window","窗口混合","cw")]):
        points=[(79+146*j,374-60*row[key]/2**20) for j,row in enumerate(data["routes"].values())]
        coords=" ".join(f"{x},{y:.2f}" for x,y in points)
        svg.append(f'<polyline points="{coords}" class="ln" style="fill:none"/>')
        for x,y in points+[(95+195*i,467)]:
            svg.append(f'<circle cx="{x}" cy="{y:.2f}" class="{color}" r="8"/>')
        label(181+195*i,477,title)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text("".join(svg)+"</svg>\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir",type=Path)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--plot",action="store_true")
    args=p.parse_args()
    path=args.output/"docs/experiments/5-10/cache.json"
    if not args.plot:
        c=read_configs(CONFIGS,args.config_dir)
        data=dict(lookup=inspect(c), budgets={t:budget(c,t) for t in [131072,1048576]},
                  routes={1024*t:routes(t*1024) for t in [1,2,4,8,16]},toy=toy())
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data,indent=2)+"\n")
    plot(json.loads(path.read_text()),args.output/"content/book/5-10/figs/routes.svg")
