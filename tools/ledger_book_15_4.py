"""15.4.3: rerun the unmodified training loop from 8.6 and extend the evaluation log."""
from pathlib import Path
import json
import math
import sys

import torch
import rlvr_book_8_6 as lab

ROOT=Path(__file__).resolve().parents[1]


@torch.no_grad()
def measure(policy,base,test,seed):
    x=test.repeat_interleave(lab.GROUP,0)
    answer=lab.rollout(policy,x,torch.Generator().manual_seed(seed+867))
    mask,events,length=lab.audit(x,answer)
    logp=policy(x,answer)
    logq=base(x,answer)
    ent=-(logp.exp()*logp).sum(-1)
    kl=(logp.exp()*(logp-logq)).sum(-1)
    counts=events["correct"].view(len(test),lab.GROUP).long().sum(1)
    hist=counts.bincount(minlength=lab.GROUP+1).tolist()
    assert sum(hist)==len(test)
    rates={str(k):sum(n*(1-math.comb(lab.GROUP-ok,k)/math.comb(lab.GROUP,k))
                      for ok,n in enumerate(hist))/sum(hist) for k in (1,2,4,8)}
    assert abs(rates["1"]-events["correct"].sum().item()/len(x))<1e-10
    assert abs(rates["8"]-counts.gt(0).sum().item()/len(test))<1e-10
    return dict(hist=hist,pass_at=rates,entropy=ent[mask].mean().item(),kl=kl[mask].mean().item(),
                reward_answer=events["correct"].float().mean().item(),
                reward_work=(.75*events["correct"].float()+.25*events["steps_ok"].float()).mean().item(),
                first_task=x[0].tolist(),first_sample=answer[0,:int(length[0])].tolist())


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train,test=lab.cases()
    standard=json.loads((ROOT/"docs/experiments/8-6/trace.json").read_text())
    runs=[]
    original=lab.evaluate
    for seed in lab.SEEDS:
        base=lab.sft(train,seed)
        # 仅在这次运行替换观察函数，训练、奖励和采样均沿用 8.6。
        def extended(m,rows,s):
            return dict(**original(m,rows,s),**measure(m,base,rows,s))
        for mode in ("outcome","work"):
            known=next(r["history"] for r in standard["runs"] if (r["seed"],r["mode"])==(seed,mode))
            try:
                lab.evaluate=extended
                history=[dict(step=0,**extended(base,test,seed))]+lab.run(base,train,test,seed,mode)
            finally:
                lab.evaluate=original
            for new,old in zip(history,known,strict=True):
                assert all(new[k]==v for k,v in old.items())
            runs.append(dict(seed=seed,mode=mode,history=history))
            print(seed,mode,history[-1]["pass_at"],flush=True)
    return dict(torch=str(torch.__version__),runs=runs)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python tools/ledger_book_15_4.py result.json")
    with Path(sys.argv[1]).open("x") as f:
        json.dump(run(),f,indent=2)
        f.write("\n")
