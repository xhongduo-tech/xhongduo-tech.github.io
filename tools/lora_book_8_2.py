"""书店助手的适配器实验。CPU，和 8.1 共用样本、起点和评卷。
python3.12 tools/lora_book_8_2.py result.json
PyTorch 2.16.0。无需网络、peft 或 GPU。NF4 只模拟舍入误差。
"""
from copy import deepcopy
from itertools import product
import json
import sys
import random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import train_book_8_1 as sft


def rounded(w):
    # bitsandbytes/functional.py 的 NF4 码本，每 64 个值使用一份最大绝对值。
    codes = w.new_tensor([-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
                          -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
                          .07958029955625534, .16093020141124725, .24611230194568634,
                          .33791524171829224, .44070982933044434, .5626170039176941,
                          .7229568362236023, 1.])
    blocks = w.view(-1,64)
    scale = blocks.abs().amax(1,keepdim=True)
    norm = blocks / torch.where(scale == 0, 1., scale)
    nearest = (norm.unsqueeze(-1)-codes).abs().argmin(-1)
    return (codes[nearest]*scale).view_as(w)


class LoRA(nn.Module):
    def __init__(self,base,rank):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(rank,base.in_features)/base.in_features**.5)
        self.B = nn.Parameter(torch.zeros(base.out_features,rank))
        self.scale = 2.0   # alpha = 2r

    def forward(self,x):
        return self.base(x)+self.scale*F.linear(F.linear(x,self.A),self.B)


def setup(base,rank,wide,nf4):
    m = deepcopy(base).requires_grad_(False)
    for name,layer in list(m.named_modules()):
        if not isinstance(layer,nn.Linear) or not name.startswith(("layers.0.","layers.1.")):
            continue
        if nf4:
            layer.weight.copy_(rounded(layer.weight))
        if wide or name.endswith((".qkv",".out")):
            m.set_submodule(name,LoRA(layer,rank))
    return m


def merged(m):
    copy = deepcopy(m)
    with torch.no_grad():
        for name,layer in list(copy.named_modules()):
            if isinstance(layer,LoRA):
                layer.base.weight.add_(layer.scale*(layer.B@layer.A))
                copy.set_submodule(name,layer.base)
    return copy


def main():
    torch.manual_seed(81)
    torch.set_num_threads(1)
    sets = sft.splits()
    tokens,d = sft.configure(sets)
    (x,y),dev,test,_ = [sft.dialogue(d,rows) for rows in sets]
    paired = [sft.dialogue(d,sft.examples("WX",[f])) for f in (0,2)]
    records = torch.tensor([[d[c] for c in f"{k}图{i}题{j}共{i+j}"]+[4]
                            for k,i,j in product("ABCDEFGHIJKLMNOPQRST",range(5),range(5))])
    base = sft.Model(len(tokens))
    opt = torch.optim.AdamW(base.parameters(),lr=.004)
    for e in range(40):
        sft.epoch(base,opt,(records,records),e)
    assert sft.ledger_judge(base,d)==100
    results = dict(torch=str(torch.__version__),seed=81)
    for name,r,wide,nf4,lr in [
        ("attn2",2,False,False,.002), ("attn8",8,False,False,.002),
        ("wide2",2,True,False,.002), ("wide8",8,True,False,.002),
        ("wide8_fast",8,True,False,.01), ("rounded8_fast",8,True,True,.01)]:
        torch.manual_seed(81)
        m = setup(base,r,wide,nf4)
        learned = [p for p in m.parameters() if p.requires_grad]
        frozen = [(p,p.clone()) for p in m.parameters() if not p.requires_grad]
        opt = torch.optim.AdamW(learned,lr=lr)
        row = dict(rank=r, wide=wide, nf4_simulation=nf4,lr=lr,trainable=sum(p.numel() for p in learned),dev=[])
        with torch.no_grad():
            row["initial_error"] = (m(x[:64])-base(x[:64])).abs().max().item()
            assert nf4 or row["initial_error"]==0
        best = -1
        for ep in range(1,4):
            order = list(range(len(x)))
            random.Random(81+ep).shuffle(order)
            m.train()
            for start in range(0,len(order),64):
                idx = order[start:start+64]
                opt.zero_grad(set_to_none=True)
                loss = sft.ce(m(x[idx]),y[idx])
                loss.backward()
                if ep==1 and start==0:
                    row["first_grads"] = [p.grad.norm().item() for p in learned[:2]]
                    assert row["first_grads"][0]==0 and row["first_grads"][1]>0
                nn.utils.clip_grad_norm_(learned,1.0)
                opt.step()
            assert all(torch.equal(p,q) and p.grad is None for p,q in frozen)
            score = sft.book_judge(m,dev,tokens,2)["exact"]
            row["dev"].append(score)
            if score>best:
                best,checkpoint = score,deepcopy(m)
                row["epoch"] = ep
        row.update(test=sft.book_judge(checkpoint,test,tokens,2),
                   paired=[sft.book_judge(checkpoint,p,tokens,1)["exact"] for p in paired],
                   ledger=sft.ledger_judge(checkpoint,d))
        with torch.no_grad():
            row["merge_max_diff"] = (merged(checkpoint)(x[:64])-checkpoint(x[:64])).abs().max().item()
            assert row["merge_max_diff"]<1e-3
        print(name,row,flush=True)
        results[name] = row
    return results


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/lora_book_8_2.py result.json")
    Path(sys.argv[1]).write_text(json.dumps(main(),indent=2)+"\n",encoding="utf-8")
