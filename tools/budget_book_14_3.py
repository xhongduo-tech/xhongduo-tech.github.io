"""Equal output-symbol budget for four strategies on the 8.7 book-card split."""
import argparse
from pathlib import Path
import json

import torch
import torch.nn.functional as F

import prm_book_8_7 as grading
import rlvr_book_8_6 as book

WIDTHS = (1, 2, 4, 8)
SEP = (book.PLUS, book.EQ, book.END)


def target(q, steps):
    # Each of eight increments is one drawing/exercise or unused. Keep zeros.
    a, x, b, y = q.T
    slot = torch.arange(4)
    add = torch.cat([a[:, None]*(slot < x[:, None]), b[:, None]*(slot < y[:, None])], 1)
    increments = add.reshape(len(q), steps, -1).sum(-1)
    after = increments.cumsum(1)
    if steps == 1:
        return torch.stack((a*x, b*y, after[:, 0]), -1)[:, None]
    return torch.stack((after-increments, increments, after), -1)


def arrange(numbers):
    return torch.stack([numbers, torch.tensor(SEP).expand_as(numbers)], -1).flatten(1)


def start(net, q, steps):
    # Condition on the requested decomposition. Use the same weights for all sizes.
    state = net.start(q)
    mode = torch.zeros_like(state)
    mode[..., WIDTHS.index(steps)] = 2.
    return state+mode


def train(q, seed):
    torch.manual_seed(seed)
    net = book.Net()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=0)
    gold = {m: arrange(target(q, m)) for m in WIDTHS}
    for _ in range(48):
        for j in torch.randperm(len(q)).split(75):
            for pick in torch.randperm(len(WIDTHS)).tolist():
                m = WIDTHS[pick]
                y = gold[m][j]
                inp = F.pad(y[:, :-1], (1, 0), value=book.BEGIN)
                h,_ = net.rnn(net.embed(inp), start(net,q[j],m))
                logits = net.head(h[:, ::2])[..., :33]
                loss = F.cross_entropy(logits.reshape(-1, 33), y[:, ::2].reshape(-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optimizer.step()
    return net.eval()


@torch.no_grad()
def draw(net, q, m, rng, width=1, scorer=None):
    # Serial: m rows. Parallel: width independent paths. Search: keep one prefix per step.
    assert width == 1 or m == 1
    batch = len(q)
    state = start(net, q, m)
    prev = torch.full((batch,1), book.BEGIN)
    prefix = torch.zeros(batch,3, dtype=torch.long)
    if scorer is None:
        state = state.repeat_interleave(width,1)
        prev = prev.repeat_interleave(width,0)
    numbers = []
    emitted = 0
    for i in range(m*3):
        h,state = net.rnn(net.embed(prev), state)
        dist = net.head(h[:,0])[:,:33].softmax(1)
        if scorer is not None:
            dist = dist.repeat_interleave(width,0)
        chosen = torch.multinomial(dist,1,generator=rng)
        emitted += 2*len(chosen)  # integer then the required separator
        if scorer is not None:
            paths = prefix.repeat_interleave(width,0)
            paths[:,i] = chosen[:,0]
            local = scorer(q.repeat_interleave(width,0), paths)[:, i]
            best = local.reshape(batch,width).argmax(1)
            prefix = paths[torch.arange(batch)*width+best]
            chosen = prefix[:, i:i+1]
        numbers.append(chosen[:,0])
        _,state = net.rnn(net.embed(chosen), state)
        prev = torch.full_like(chosen, SEP[i%3])
    assert emitted == batch*6*m*width
    return torch.stack(numbers,1).reshape(batch,-1,m,3)


@torch.no_grad()
def assess(net, orm, prm, test, seed):
    results = {}
    row = torch.arange(len(test))
    gold = target(test, 1)
    for w in WIDTHS:
        def generator(offset):
            return torch.Generator().manual_seed(10000*seed+10*w+offset)
        a = draw(net, test, 1, generator(0), width=w)[:,:,0]
        q = test.repeat_interleave(w,0)
        totals = a[:,:,2]
        majority = (totals[:,None,:] == totals[:,:,None]).sum(-1).argmax(1)
        best = orm(q,a.flatten(0,1))[:,-1].reshape(len(test), w).argmax(1)
        candidates = {
            "vote": a[row,majority][:,None],
            "orm": a[row,best][:,None],
            "prm": draw(net, test, 1, generator(0 if w == 1 else 1), width=w, scorer=prm)[:,0],
            "serial": draw(net, test, w, generator(0 if w == 1 else 2))[:,0],
        }
        if w == 1:
            assert all(torch.equal(candidate,a) for candidate in candidates.values())
        hit = (totals == gold[:,0,2,None])
        record = {"pass": int(hit.any(1).sum()), "any_exact": int((a == gold).all(-1).any(1).sum())}
        for kind, candidate in candidates.items():
            ref = target(test, w if kind == "serial" else 1)
            correct = candidate[:,-1,2] == ref[:,-1,2]
            exact = (candidate == ref).all(2).all(1)
            assert not (exact & ~correct).any()
            record[kind] = [int(correct.sum()), int(exact.sum())]
            record[kind+"_hits"] = "".join(str(int(x)) for x in correct)
        results[str(w*6)] = record
    return results


def run(trainset, test, seed):
    net = train(trainset, seed)
    q = trainset.repeat_interleave(32,0)
    paths = draw(net, q, 1, torch.Generator().manual_seed(seed+90))[:,0,0]
    local, hit = grading.labels(q, paths)
    data = dict(q=q, answers=paths, local=local.float(), hit=hit.float())
    orm = grading.fit(seed+11, data, "orm").eval()
    prm = grading.fit(seed+11, data, "local").eval()
    return dict(seed=seed, trained_hits=int(hit.sum()), test=assess(net,orm,prm,test,seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trainset, test = book.cases()
    for m in WIDTHS:
        assert torch.equal(target(test, m)[:,-1,2], target(test, 1)[:,0,2])
    results = dict(torch=str(torch.__version__), runs=[])
    with args.out.open("x") as f:
        for seed in grading.SEEDS:
            rec = run(trainset, test, seed)
            results["runs"].append(rec)
            print(seed, [{k:v for k,v in r.items() if not k.endswith("_hits")} for r in rec["test"].values()], flush=True)
            f.seek(0)
            json.dump(results, f, indent=2)
            f.write("\n")
            f.truncate()
            f.flush()
