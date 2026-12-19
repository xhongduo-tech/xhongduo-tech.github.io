"""What survives inside one 48 x 48 patch? No pretrained weights or language model."""
import argparse
from collections import Counter
import json
from pathlib import Path
from patches_book_11_10 import ROOT, read

OUT = ROOT / "docs/experiments/11-10/collisions.json"


def experiment(local):
    import torch
    from transformers import Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedVisionEmbedder
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor
    torch.set_num_threads(1)
    torch.manual_seed(1110)
    torch.use_deterministic_algorithms(True)
    cfg = Gemma4UnifiedConfig.from_dict(read(local,0))
    proc = Gemma4UnifiedImageProcessor(max_soft_tokens=70)
    coords = [(i,j) for i in range(8) for j in range(8)]
    img = torch.full((64,3,336,336),235,dtype=torch.uint8)
    img[:,:,:,168:170] = 150
    img[:,:,199:201,190:307] = 80
    for n,(i,j) in enumerate(coords):
        img[n,:,144+i*6:150+i*6,192+j*6:198+j*6] = 22
    data = proc(images=list(img),do_resize=False,return_tensors="pt")
    pos, px = data["image_position_ids"], data["pixel_values"]
    assert (pos == pos[:1]).all() and pos[0,25].tolist()==[4,3]
    assert torch.nonzero((px!=px[:1]).any(0).any(-1)).flatten().tolist()==[25]
    x = px[:,25:26,:].contiguous()
    block = (x * 255).round().long().reshape(64,48,48,3)
    assert torch.equal(block, img[:,:,144:192,192:240].permute(0,2,3,1))
    def ids(tensor):
        return torch.unique(tensor.reshape(64,-1),dim=0,return_inverse=True)[1].tolist()
    out = {"cells":coords, "raw":ids(block)}
    for side in (1,2,3,4,8):
        # The denominators are equal for all pooled entries at a given side length.
        sums = block.reshape(64,side,48//side,side,48//side,3).sum((2,4))
        out[str(side)] = ids(sums)
    with torch.inference_mode():
        model = Gemma4UnifiedVisionEmbedder(cfg.vision_config,cfg.text_config).eval()
        model.pos_embedding.normal_(0,.02)
        y = model(x,pos[:,25:26],return_dict=True).pooler_output
        assert y.shape == (64,1,3840)
        out["embedded"] = ids((y*1e4).round().long())
    return out


def report(data):
    assert len(data["cells"]) == 64
    for name, ids in data.items():
        if name=="cells": continue
        assert len(ids)==64
        groups = Counter(ids)
        def best(label):
            counts = Counter((key,label(i,j)) for key,(i,j) in zip(ids,data["cells"]))
            return sum(max(counts[key,0],counts[key,1]) for key in groups)
        print(name, "exact",len(groups),"sizes",dict(Counter(groups.values())),
              "left",best(lambda i,j:j<4),"odd",best(lambda i,j:j%2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--local",type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists(): parser.error("must use a new file")
    data = experiment(args.local) if args.out else json.loads(OUT.read_text())
    report(data)
    if args.out:
        with args.out.open("x") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
