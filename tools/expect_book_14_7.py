"""Cross the loss and decision rule on identical 28-way heads. Fixed new split."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from loop_book_14_7 import CARDS, TEST, Ledger, examples

hold = [(u, v) for u, v in CARDS if (u-v) % 5 == 3]
train = [q for q in CARDS if q not in hold]
assert len(hold) == 20 and set(hold).isdisjoint(TEST)
assert {u+2*v for u,v in train} == set(range(28))


def expectation(logits):
    return (logits.softmax(-1) * torch.arange(28)).sum(-1)


@torch.no_grad()
def score(net, cards):
    x, y = examples(cards)
    logits = net(x)
    out = {}
    for name, z in (("mode", logits.argmax(-1)), ("mean", expectation(logits).round().long())):
        out[name] = dict(hits=int((z == y).sum()), predictions=z.tolist(),
                         abs_error=int((z-y).abs().sum()))
    return out


def run(seed, loss_name):
    torch.manual_seed(seed)
    net = Ledger(128, 6, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9,.95), weight_decay=.1, foreach=False)
    stream = torch.Generator().manual_seed(seed+14700)
    data = examples(train)
    for t, ids in enumerate(torch.randint(80, (800, 32), generator=stream)):
        x, y = [v[ids] for v in data]
        opt.param_groups[0]["lr"] = .001 * min(1., (t+1)/10)
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        if loss_name == "ce":
            loss = F.cross_entropy(logits, y)
        else:
            loss = F.mse_loss(expectation(logits)/27, y/27)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    result = dict(seed=seed, loss=loss_name, train=score(net, train), test=score(net, hold))
    print(seed, loss_name, [[result[s][d]["hits"] for d in ("mode","mean")] for s in ("train","test")], flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs = [run(i, name) for i in (17,29,43) for name in ("ce","mse")]
    with Path(sys.argv[1]).open("x") as dst:
        json.dump(dict(torch=str(torch.__version__),train=train,test=hold,runs=runs), dst, indent=1)
        dst.write("\n")
