"""Read only four pinned model configuration files and test a timestamp example."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
from urllib.request import urlopen

BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-7"
FILES={
 "janus":("deepseek-ai/Janus-Pro-1B","960ab33191f61342a4c60ae74d8dc356a39fafcb",
          "f139271ec1933cee5bd9242387da884dc4afd0ddd34ecc9987c0db60e5ce0443"),
 "bagel":("ByteDance-Seed/BAGEL-7B-MoT","5019f57d168e5816e8f3f701b17cc816bb7cf24b",
          "0795703a1d2ceeaa44bfe1275ef29b3c0dce6c4e1d479ea1cd3e9dd0967c1810"),
 "qwen25":("Qwen/Qwen2.5-Omni-3B","f75b40e3da2003cdd6e1829b1f420ca70797c34e",
           "20790f362c37a1718a3e764f597ae33dfc20177399762018dffaabf8321d4dd1"),
 "qwen3":("Qwen/Qwen3-Omni-30B-A3B-Instruct","26291f793822fb6be9555850f06dfe95f2d7e695",
          "eab5093d47807aaf894119506b238b2b1cee70d08456e894fee9a012d88f2e0d"),
}


def inspect(directory=None):
    summary={}
    for key,(repo,revision,digest) in FILES.items():
        url=f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
        if directory: raw=(directory/key/"config.json").read_bytes()
        else:
            with urlopen(url,timeout=30) as src:raw=src.read(100000)
        if sha256(raw).hexdigest()!=digest:raise ValueError(url)
        j=json.loads(raw)
        result={"url":url,"sha256":digest,"type":j["model_type"]}
        if key=="janus":
            img=j["vision_config"]["params"]
            generator=j["gen_vision_config"]["params"]
            result.update(size=img["image_size"],vision=img["model_name"],
                          width=j["language_config"]["hidden_size"],code_width=generator["n_embed"],
                          codebook=generator["image_token_size"])
        elif key=="bagel":
            result.update(width=j["llm_config"]["hidden_size"],
                          vision_patch=j["vit_config"]["patch_size"],
                          latent_patch=j["latent_patch_size"],vae=j["vae_config"],
                          understanding=j["visual_und"],generation=j["visual_gen"])
        else:
            think=j["thinker_config"]
            text=think["text_config"]
            vis=think["vision_config"]
            result.update(width=text["hidden_size"],temporal=vis["temporal_patch_size"],
                          patch=vis["patch_size"],merge=vis["spatial_merge_size"],
                          mrope=text["rope_scaling"]["mrope_section"],
                          ticks=think["position_id_per_seconds"],audio_out=j["enable_audio_output"])
            if key=="qwen3":
                result.update(experts=text["num_experts"],active=text["num_experts_per_tok"],
                              groups=j["talker_config"]["num_code_groups"])
            else:result.update(speech=j["token2wav_config"]["model_type"])
        summary[key]=result
    return summary


def pointer(t):
    # Blue for [0,1s), red for [1s,2s), and so on.
    return ("blue","red")[(t//1000)%2]


def align(delta):
    # Command times are uniformly spaced in the middle of 100-ms bins.
    rows=[]
    for t in range(1050,3050,100):
        recorded=t+delta
        camera=recorded//200*200
        rows.append([t,camera,pointer(t),pointer(camera)])
    return rows


def report(data):
    for key,j in data["models"].items():
        assert j["sha256"]==FILES[key][2]
        print(key,j)
        if key.startswith("qwen"):
            step=j["patch"]*j["merge"]
            assert 448%step==0
            print("eight frames",8//j["temporal"]*(448//step)**2,
                  "sections",sum(j["mrope"]))
    for delta in (-300,-100,0,100,300):
        rows=align(delta)
        assert rows==data["cases"][str(delta)]
        print(delta,sum(t==p for _,_,t,p in rows),len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--local",type=Path)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    if opts.out:
        if opts.out.exists():p.error("use new --out")
        data=dict(models=inspect(opts.local),
                  cases={str(delta):align(delta) for delta in (-300,-100,0,100,300)})
        with opts.out.open("x",encoding="utf-8") as stream:
            json.dump(data,stream,indent=2)
            stream.write("\n")
    elif opts.local:p.error("use --local with --out")
    else:data=json.loads((BASE/"omni.json").read_text())
    report(data)
