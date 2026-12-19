"""Compare two interfaces to vision, with pinned configs and random, untrained parameters."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parents[1]
FILES=[
    ("google/gemma-4-12B-it","43c9d014b231474fa7212dbb48a762566c2b255d",
     "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9"),
    ("llava-hf/llava-1.5-7b-hf","b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
     "0bde54495c54bcc346064a0d314b010d1c4d3ca7f7e583b6f711949a35352c0f"),
]


def read(local,key):
    name,ref,digest=FILES[key]
    url=f"https://huggingface.co/{name}/resolve/{ref}/config.json"
    if local:
        raw=(local/(name.split("/")[-1]+"-config.json")).read_bytes()
    else:
        with urlopen(url,timeout=40) as stream:
            raw=stream.read(100000)
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError(url)
    return json.loads(raw)


def observe(local):
    import torch
    import torchvision
    import transformers
    from transformers import CLIPVisionModel,CLIPVisionConfig,LlavaConfig,Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedVisionEmbedder
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor,convert_image_to_patches
    from transformers.models.llava.modeling_llava import LlavaMultiModalProjector
    torch.set_num_threads(1)
    torch.manual_seed(1110)
    torch.use_deterministic_algorithms(True)
    g=Gemma4UnifiedConfig.from_dict(read(local,0))
    l=LlavaConfig.from_dict(read(local,1))
    gv,lv=g.vision_config,l.vision_config
    summary=dict(stack=[str(torch.__version__),str(torchvision.__version__),transformers.__version__],
                 sources=FILES,gemma=dict(patch=gv.patch_size,merge=gv.pooling_kernel_size,
                    hidden=gv.mm_embed_dim,text=g.text_config.hidden_size,audio=g.audio_config.audio_samples_per_token),
                 llava=dict(patch=lv.patch_size,side=lv.image_size,hidden=lv.hidden_size,
                            layers=lv.num_hidden_layers,text=l.text_config.hidden_size,selected=l.vision_feature_layer))
    # Two pages with a column rule and an underline. Only the small ink mark changes.
    imgs=torch.full((2,3,336,336),235,dtype=torch.uint8)
    imgs[:,:,:,168:170]=150
    imgs[:,:,176:178,216:307]=80
    imgs[1,:,154:160,230:236]=22
    before=convert_image_to_patches(imgs[0],16)
    processor=Gemma4UnifiedImageProcessor(max_soft_tokens=70)
    data=processor(images=list(imgs),do_resize=False,return_tensors="pt")
    pos=data["image_position_ids"]
    mask=(pos!=-1).all(-1)
    x=data["pixel_values"]
    assert mask[0].sum()==49 and torch.equal(mask[0],mask[1])
    assert pos[0,25].tolist()==[4,3]
    pixels=convert_image_to_patches(imgs[0],48).float()/255
    torch.testing.assert_close(x[0,mask[0]],pixels)
    count=lambda y:int(((y[1]-y[0]).abs().amax(-1)>1e-6).sum())
    summary["raw"]=[list(before.shape),list(x.shape),int(mask[0].sum()),count(x)]
    with torch.inference_mode():
        enc=Gemma4UnifiedVisionEmbedder(gv,g.text_config).eval()
        # The bare constructor starts this table at zero. Use a seeded, nonzero table.
        enc.pos_embedding.normal_(0,.02)
        y=enc(x,pos,return_dict=True).pooler_output
        summary["direct"]=[list(y.shape),count(y),int((x[0]!=x[1]).sum())]
    del enc
    summary["resized"]={}
    for budget in (70,140,280,560,1120):
        data=processor(images=imgs[0],do_resize=True,max_soft_tokens=budget,return_tensors="pt")
        coords=data["image_position_ids"][0]
        summary["resized"][str(budget)]=[int(coords[:,0].max()+1),int((coords[:,0]>=0).sum())]
    # Keep dimensions of the image and its grid, reduce widths/layers for the CPU comparison.
    mini=CLIPVisionConfig(image_size=lv.image_size,patch_size=lv.patch_size,hidden_size=64,
                          intermediate_size=128,num_attention_heads=4,num_hidden_layers=2)
    clip=CLIPVisionModel(mini).eval()
    l.vision_config=mini
    l.text_config.hidden_size=96
    proj=LlavaMultiModalProjector(l).eval()
    # The local experiment uses [0,1] intensities for both branches.
    with torch.inference_mode():
        hidden=clip(pixel_values=imgs.float()/255,output_hidden_states=True).hidden_states
        chosen=hidden[l.vision_feature_layer][:,1:]
        pooled=proj(chosen)
    summary["tower"]=[list(hidden[0].shape),count(hidden[0][:,1:]),list(chosen.shape),
                      count(chosen),list(pooled.shape),count(pooled)]
    return summary


def report(data):
    for key,value in data.items():
        print(key,value)
    p=data["gemma"]
    assert p["patch"]*p["merge"]==48
    assert data["raw"]==[[441,768],[2,70,6912],49,1]
    assert data["direct"]==[[2,70,3840],1,108]
    assert data["tower"]==[[2,577,64],1,[2,576,64],576,[2,576,96],576]
    for side,valid in data["resized"].values():
        assert side**2==valid


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--local",type=Path)
    args=parser.parse_args()
    if args.out:
        if args.out.exists():parser.error("use a new --out")
        data=observe(args.local)
        report(data)
        with args.out.open("x") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        report(json.loads((ROOT/"docs/experiments/11-10/patches.json").read_text()))
