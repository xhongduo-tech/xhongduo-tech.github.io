"""A four-slot, local-only color retrieval simulator. No robot or control interface."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"docs/experiments/11-8"
DIGEST="74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
COLORS=("red","blue")
SEEN=((0,1),(1,2),(2,3),(0,3))
NOVEL=((0,2),(1,3))


def scenes():
    for index in range(12):
        for a,b in SEEN+NOVEL:
            if index<8 and (a,b) in NOVEL:continue
            group="train" if index<6 else "dev" if index<8 else "new" if (a,b) in NOVEL else "familiar"
            for r,bp in ((a,b),(b,a)):
                yield (index,r,bp,group)


def render(index,red,blue):
    """The two counterfactual colors share their slot-dependent shape and background."""
    import numpy as np
    g=np.random.default_rng(1180+index)
    bg=g.integers(208,249,3)
    im=np.empty((512,512,3),dtype=np.uint8)
    im[:]=bg
    ink=np.array((42,48,53))
    im[377:404,:]=g.integers(99,173,3)
    im[377:382,:]=ink
    palettes=[np.array([g.integers(170,231),g.integers(24,74),g.integers(30,77)]),
              np.array([g.integers(27,72),g.integers(64,115),g.integers(168,221)])]
    for j in range(4):
        x=int(64+128*j+g.integers(-6,7))
        y=int(g.integers(144,203))
        w=int(g.integers(40,52))
        im[404:421,128*j+3:128*j+125]=ink
        im[421:469,128*j+4:128*j+124]=bg*0.9
        if j not in (red,blue):continue
        color=palettes[int(j==blue)]
        im[y-4:377,x-w-3:x+w+3]=ink
        im[y:373,x-w:x+w]=color
        im[y:373,x-w:x-w+9]=color*.67
        im[y+23:y+27,x-w+20:x+w-10]=bg
        im[y+38:y+41,x-w+20:x+w-27]=bg
        im[346:360,x-w+9:x+w]=bg
        im[360:366,x-w+9:x+w-4]=color*.65
    return im


def features(source,out):
    import numpy as np
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import Idefics3ForConditionalGeneration
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert sha256((source/"model.safetensors").read_bytes()).hexdigest()==DIGEST
    tok=Tokenizer.from_file(str(source/"tokenizer.json"))
    model=Idefics3ForConditionalGeneration.from_pretrained(
        source,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa"
    ).model.eval().requires_grad_(False)
    assert model.image_seq_len==64
    text=[]
    for c in COLORS:
        prompt=("<|im_start|>User:<fake_token_around_image><global-img>"+"<image>"*64+
                f"<fake_token_around_image>Move to the {c} book.<end_of_utterance>\nAssistant:")
        text.append(tok.encode(prompt).ids)
    tokens=torch.tensor(text)
    mask=tokens==model.config.image_token_id
    assert mask.sum()==128 and tokens.shape==(2,81)
    all_states=[]
    with torch.inference_mode():
        template=model.text_model.get_input_embeddings()(tokens)
        for k,(j,r,b,group) in enumerate(scenes()):
            arr=render(j,r,b)
            rgb=torch.from_numpy(arr).float().permute(2,0,1)[None,None]/127.5-1
            projected=model.get_image_features(rgb,return_dict=True).pooler_output[0]
            assert projected.shape==(64,576)
            emb=template.clone()
            emb[mask]=projected.repeat(2,1)
            states=model.text_model(inputs_embeds=emb,use_cache=False).last_hidden_state
            if not k:
                direct=model(input_ids=tokens[:1],pixel_values=rgb,use_cache=False).last_hidden_state
                print("first sample maximum difference",float((states[:1]-direct).abs().max()),flush=True)
                torch.testing.assert_close(states[:1],direct,atol=.001,rtol=.001)
            all_states.append(states[:,-1,:].clone())
            if k%8==0:print(k,group,flush=True)
    with out.open("xb") as f:
        np.savez(f,h=torch.stack(all_states).numpy(),ids=tokens.numpy(),
                 torch=str(torch.__version__),transformers=transformers.__version__)


def cases():
    return [(j,red,blue,c,g) for j,red,blue,g in scenes() for c in range(2)]


def teacher(target,p):
    return "L" if p>target else ("R" if p<target else "P")


def trial(commands,target,start,limit=5):
    p=start
    trace=""
    for _ in range(limit):
        action=commands[p]
        trace+=action
        if action=="P":return trace,"goal" if p==target else "wrong"
        p+=1 if action=="R" else -1
        if not 0<=p<4:return trace,"edge"
    return trace,"timeout"


def evaluate(table,group,mode="normal"):
    rows=cases()
    assert len(rows)==len(table)
    results=[]
    correct=0
    for i,(scene,r,b,c,g) in enumerate(rows):
        if group!=g:continue
        j=i^(dict(normal=0,language=1,image=2,both=3)[mode])
        slot=(r,b)[c]
        commands=table[j]
        correct+=sum(teacher(slot,p)==a for p,a in enumerate(commands))
        for p in range(4):
            trace,ending=trial(commands,slot,p)
            results.append((i,p,trace,ending))
    counts=Counter(t[3] for t in results)
    return dict(n=len(results),one=correct,**{k:counts[k] for k in ["goal","wrong","edge","timeout"]})


def learn(path):
    import numpy as np
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=cases()
    with np.load(path,allow_pickle=False) as z:
        hid=torch.from_numpy(z["h"]).flatten(0,1)
        tokens=z["ids"].tolist()
        version=str(z["transformers"])
    assert hid.shape==(len(rows),576)
    train=torch.tensor([i for i,row in enumerate(rows) if row[-1]=="train"])
    ref=hid[train]
    norm=(hid-ref.mean(0))/ref.std(0).clamp_min(.00001)
    # Unit RMS across 576 visual-language coordinates. Scale each one-hot arm coordinate.
    features=torch.cat([norm[:,None,:].expand(-1,4,-1),
                        (torch.eye(4)*12)[None].expand(len(rows),-1,-1)],dim=-1)
    values=torch.tensor([["LRP".index(teacher((r,b)[c],p)) for p in range(4)]
                          for scene,r,b,c,g in rows])

    def fit(seed):
        torch.manual_seed(seed)
        head=nn.Sequential(nn.Linear(580,128),nn.GELU(),nn.Linear(128,3))
        opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
        history=[]
        best=None
        for step in range(1,201):
            pred=head(features[train])
            loss=nn.functional.cross_entropy(pred.reshape(-1,3),values[train].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%20==0:
                table=["".join("LRP"[a] for a in row)
                       for row in head(features).detach().argmax(-1).tolist()]
                dev=evaluate(table,"dev")
                history.append(dict(step=step,loss=float(loss.detach()),dev=dev))
                if best is None or dev["goal"]>best[0]:
                    best=dev["goal"],step,table
        return dict(seed=seed,params=sum(p.numel() for p in head.parameters()),
                    history=history,chosen=best[1],actions=best[2])
    return dict(versions=[str(torch.__version__),version],prompts=tokens,runs=[fit(s) for s in [118,119,120]])


def report(data):
    for r in data["runs"]:
        assert r["chosen"]==max(r["history"],key=lambda d:d["dev"]["goal"])["step"]
        assert r["params"]==581*128+129*3
        table=r["actions"]
        assert all(len(q)==4 and set(q)<=set("LRP") for q in table)
        print(r["seed"],r["chosen"],r["params"],"train",evaluate(table,"train"),"dev",evaluate(table,"dev"))
        for group in ("familiar","new"):
            print(group,evaluate(table,group),[evaluate(table,group,m)["goal"]
                                              for m in ("language","image","both")])
    for group in ("familiar","new"):
        counter=Counter()
        for r in data["runs"]:counter.update(evaluate(r["actions"],group))
        print(group,"combined",dict(counter))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path)
    p.add_argument("--features",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--read",type=Path,default=ROOT/"actions.json")
    args=p.parse_args()
    if args.model:
        if not args.features or args.features.exists():p.error("new --features required")
        features(args.model,args.features)
    if args.features:
        if not args.out or args.out.exists():p.error("new --out required")
        result=learn(args.features)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    elif args.out:p.error("use --features with --out")
    else:result=json.loads(args.read.read_text())
    report(result)
