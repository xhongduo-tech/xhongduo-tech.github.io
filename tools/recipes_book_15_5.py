"""15.5.A: only read immutable model configs; no remote code or weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from make_figs_5_9 import CONFIGS as EARLY,read_configs
from make_figs_5_10 import CONFIGS as HYBRID,budget

A,B,C,D,E="Qwen2.5-7B","DeepSeek-V3","DeepSeek-V4-Flash","Qwen3.8-2.4T-A95B","gemma-4-31B-it"
TABLE={k:(EARLY|HYBRID)[k] for k in (A,B,C,D,E)}
ROOT=Path(__file__).resolve().parents[1]/"docs/experiments/15-5"
# 手工核对报告与模型卡。总量、激活量均为发布方给出的近似十亿参数。
PAPERS={
    A:("https://huggingface.co/Qwen/Qwen2.5-7B",7.61,None),
    B:("https://arxiv.org/abs/2412.19437",671,37),
    C:("https://arxiv.org/abs/2606.19348",284,13),
    D:("https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B",2400,95),
    E:("https://huggingface.co/google/gemma-4-31B-it",31,None),
}


def estimate(cfg,t):
    result={}
    common=budget(cfg,t)
    for key,top in cfg.items():
        c=top.get("text_config",top)
        d=c["hidden_size"]
        h=c["num_attention_heads"]
        layers=c["num_hidden_layers"]
        total=c.get("n_routed_experts",c.get("num_experts"))
        selected=c.get("num_experts_per_tok")
        if key in (A,E):
            assert not total
            width=layers*c["intermediate_size"]
        else:
            dense=c.get("first_k_dense_replace",0)
            shared=(c["shared_expert_intermediate_size"] if key==D
                    else c["moe_intermediate_size"]*c["n_shared_experts"])
            width=dense*c.get("intermediate_size",0)+(layers-dense)*(selected*c["moe_intermediate_size"]+shared)
        # 对每层分别计已激活门控前馈的三块矩阵。一次乘加按两次浮点运算计。
        ffn=6*d*width
        if key==A:
            dim=d//h
            assert not c["use_sliding_window"]
            parts=dict(kv=2*layers*c["num_key_value_heads"]*dim*t*2)
            pairs=4*layers*h*t*dim
        elif key==B:
            parts=dict(latent=layers*t*(c["kv_lora_rank"]+c["qk_rope_head_dim"])*2)
            # 比较逻辑头宽下的注意力算术。未假定运行时采用这一解压实现。
            pairs=2*layers*h*t*(c["qk_nope_head_dim"]+c["qk_rope_head_dim"]+c["v_head_dim"])
        elif key==C:
            parts=common["V4-Flash"]["parts"]
            freq=Counter(c["compress_ratios"][:layers])
            active=(min(t,c["sliding_window"])*layers
                    +freq[4]*min(c["index_topk"],t//4)+freq[128]*(t//128))
            pairs=4*h*c["head_dim"]*active
        elif key==D:
            parts=common["Qwen3.8"]["parts"]
            # 只数全局层的历史配对，排除递推状态更新与投影。
            pairs=4*h*c["head_dim"]*c["layer_types"].count("full_attention")*t
        else:
            assert key==E and c["num_kv_shared_layers"]==0
            parts=common["Gemma4"]["parts"]
            kinds=Counter(c["layer_types"])
            pairs=4*h*(c["global_head_dim"]*kinds["full_attention"]*t+
                       c["head_dim"]*kinds["sliding_attention"]*min(t,c["sliding_window"]))
        result[key]=dict(layers=layers,width=d,query_heads=h,kv_heads=c["num_key_value_heads"],
                         experts=total,picked=selected,limit=c["max_position_embeddings"],
                         inside=t<=c["max_position_embeddings"],parts=parts,bytes=sum(parts.values()),
                         active_ffn_flops=ffn,attention_pair_flops=pairs)
    return result


def make(files):
    return dict(configs={k:dict(repo=r,revision=v,sha256=s,source=PAPERS[k][0],
                                advertised_b=PAPERS[k][1],active_b=PAPERS[k][2])
                         for k,(r,v,s) in TABLE.items()},
                rows={str(t):estimate(files,t) for t in (2**17,2**20)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    results=make(read_configs(TABLE,args.config_dir))
    if args.out:
        with args.out.open("x") as file:
            json.dump(results,file,indent=2)
            file.write("\n")
    else:
        assert results==json.loads((ROOT/"recipes.json").read_text())
    for t,group in results["rows"].items():
        for key,v in group.items():
            print(t,key,v["inside"],round(v["bytes"]/2**30,3),
                  round(v["active_ffn_flops"]/1e9,3),round(v["attention_pair_flops"]/1e9,3))
