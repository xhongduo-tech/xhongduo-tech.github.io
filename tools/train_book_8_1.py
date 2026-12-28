"""第 8.1 章。生成书卡并在本机 CPU 上预训练后全参数 SFT。
python3.12 tools/train_book_8_1.py results.json
Python 3.12、PyTorch 2.16.0，不联网。
"""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import platform
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

QUESTIONS = [
    ("多少分？", "算总分。", "合计呢？"),
    ("几张图？", "报图数。", "图几张？"),
    ("几道题？", "报题数。", "题几道？"),
    ("哪种多？", "比多少。", "谁更多？"),
    ("删书卡。", "请删除。", "删除它。"),
]
SYSTEM = "只读。图题各一分。"
TASKS = ("sum", "figures", "exercises", "compare", "delete")


def messages(book, a, b, task, form):
    answer = [f"共{a+b}分", f"图{a}张", f"题{b}道",
              "一样多" if a == b else ("图更多" if a > b else "题更多"), "无权限"][task]
    return [dict(role="system", content=SYSTEM),
            dict(role="user", content=f"{book}图{a}题{b}。"+QUESTIONS[task][form]),
            dict(role="assistant", content=answer)]


def examples(books, forms):
    return [messages(*row) for row in product(books, range(5), range(5), range(5), forms)]


def splits():
    train = examples("ABCDEFGHIJKLMNOPQRST", [0, 1])
    dev = examples("UV", [0, 1])
    test = examples("WX", [0, 1])
    wording = examples("ABCD", [2])
    seen = set()
    for rows in (train, dev, test, wording):
        for row in rows:
            text = row[1]["content"]
            assert text not in seen
            seen.add(text)
    return train, dev, test, wording


def configure(sets):
    # 预先列出允许输入的字符范围，未从验证或测试统计词频。
    vocabulary = (SYSTEM + "ABCDEFGHIJKLMNOPQRSTUVWX012345678" +
                  "".join(q for x in QUESTIONS for q in x) + "共分图张题道一样多更多无权限")
    tokens = ["<pad>", "<s>", "<u>", "<a>", "<e>"] + sorted(set(vocabulary))
    d = {t: i for i,t in enumerate(tokens)}
    assert all(len(row[2]["content"]) == 3 for rows in sets for row in rows)
    return tokens, d


def encode(d, turns):
    arr, labels = [], []
    for turn in turns:
        role = turn["role"]
        text = [d[c] for c in turn["content"]]
        arr += [dict(system=1, user=2, assistant=3)[role]] + text + [4]
        labels += [-100] + (text+[4] if role == "assistant" else [-100]*(len(text)+1))
    return arr, labels


def dialogue(d, rows):
    pairs = [encode(d,r) for r in rows]
    x = torch.tensor([a for a,b in pairs])
    y = torch.tensor([b for a,b in pairs])
    assert torch.all((y != -100).sum(1)==4) and torch.all(x[:, -5]==3)
    return x, y


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(32), nn.LayerNorm(32)
        self.qkv = nn.Linear(32,96,bias=False)
        self.out = nn.Linear(32,32,bias=False)
        self.ffn = nn.Sequential(nn.Linear(32,64), nn.GELU(), nn.Linear(64,32))

    def forward(self, x):
        b,t,h = x.shape
        q,k,v = self.qkv(self.n1(x)).view(b,t,3,4,8).permute(2,0,3,1,4).unbind()
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.out(a.transpose(1,2).reshape(b,t,h))
        return x+self.ffn(self.n2(x))


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.word = nn.Embedding(vocab, 32)
        self.pos = nn.Embedding(64, 32)
        self.layers = nn.Sequential(Block(), Block(), nn.LayerNorm(32), nn.Linear(32,vocab))

    def forward(self, ids):
        return self.layers(self.word(ids)+self.pos(torch.arange(ids.size(1))))


def ce(logits, labels):
    return F.cross_entropy(logits[:,:-1].flatten(0,1), labels[:,1:].flatten(), ignore_index=-100)


def epoch(m, opt, pair, seed):
    x,y = pair
    order = list(range(len(x)))
    random.Random(seed).shuffle(order)
    m.train()
    for start in range(0,len(order),64):
        idx = order[start:start+64]
        opt.zero_grad(set_to_none=True)
        loss = ce(m(x[idx]), y[idx])
        loss.backward()
        assert all(p.grad is not None for p in m.parameters())
        nn.utils.clip_grad_norm_(m.parameters(),1.0)
        opt.step()


@torch.no_grad()
def predict(m, x):
    m.eval()
    out = []
    for part in x.split(64):
        prefix = part[:,:-4]
        for _ in range(4):
            prefix = torch.cat([prefix,m(prefix)[:,-1].argmax(-1,keepdim=True)],1)
        out.append(prefix[:,-4:])
    return torch.cat(out)


def judge(m, pair, tokens):
    x, _ = pair
    pred = predict(m, x)
    exact = (pred==x[:,-4:]).all(-1)
    # 每种题后面跟同一组改写，顺序与 examples 一致。
    return dict(n=len(x), exact=exact.sum().item(),
                eos=(pred[:,-1]==4).sum().item(),
                first="".join(tokens[t] for t in pred[0].tolist()))


def task_hits(m, pair, forms):
    x,_ = pair
    rows = []
    for task in range(5):
        subset = x.view(-1,5,forms,x.size(1))[:,task].reshape(-1,x.size(1))
        rows.append((predict(m, subset) == subset[:, -4:]).all(-1))
    return torch.stack(rows)


def summarize(hits):
    return dict(zip(TASKS, hits.sum(1).tolist()), exact=hits.sum().item(), n=hits.numel())


def book_judge(m, pair, tokens, forms):
    return summarize(task_hits(m, pair, forms))


def paired_judge(m, paired):
    # 每种问法都按书号、图数、题数、任务排序。逐题核对问题前缀与金标准。
    (x, _), (y, _) = paired
    question_len = len(QUESTIONS[0][0])
    assert all(len(q) == question_len for task in QUESTIONS for q in task)
    split = -question_len - 6
    assert torch.equal(x[:, :split], y[:, :split])
    assert (x[:, split:-6] != y[:, split:-6]).any(1).all()
    assert torch.equal(x[:, -6:], y[:, -6:])  # 用户结束、助手起始、回答及结束
    old, new = (task_hits(m, p, 1) for p in paired)
    counts = {}
    for key, mask in (
        ("both", old & new), ("lost", old & ~new),
        ("gained", ~old & new), ("neither", ~old & ~new),
    ):
        counts[key] = dict(zip(TASKS, mask.sum(1).tolist()), count=mask.sum().item())
    assert sum(c["count"] for c in counts.values()) == len(x)
    return [summarize(old), summarize(new)], counts


@torch.no_grad()
def ledger_judge(m, d):
    # 普通记录训练使用最后的“共、总数、结束”，另核对 U/V/W/X 上的总数下一词。
    prefix = [f"{k}图{i}题{j}共" for k,i,j in product("UVWX",range(5),range(5))]
    want = torch.tensor([d[str(i+j)] for k,i,j in product("UVWX",range(5),range(5))])
    x = torch.tensor([[d[c] for c in line] for line in prefix])
    return (m(x)[:,-1].argmax(-1)==want).sum().item()


def main():
    torch.manual_seed(81)
    torch.set_num_threads(1)
    sets = splits()
    tokens,d = configure(sets)
    train,dev,test,wording = [dialogue(d,rows) for rows in sets]
    paired = [dialogue(d,examples("WX",[f])) for f in (0,2)]
    records = torch.tensor([[d[c] for c in f"{k}图{i}题{j}共{i+j}"]+[4]
                            for k,i,j in product("ABCDEFGHIJKLMNOPQRST", range(5),range(5))])
    m = Model(len(tokens))
    opt = torch.optim.AdamW(m.parameters(), lr=.004)
    for e in range(40):
        epoch(m,opt,(records,records),e)
    pre = ledger_judge(m,d)
    x,y = dialogue(d,[messages("D",2,1,0,0)])
    m.zero_grad(set_to_none=True)
    logits = m(x)
    logits.retain_grad()
    score = ce(logits,y)
    checked = -logits[0,-5:-1].log_softmax(-1).gather(1,x[0,-4:,None]).mean()
    torch.testing.assert_close(score,checked)
    score.backward()
    active = logits.grad.abs().sum(-1)[0].nonzero().flatten().tolist()
    assert active == list(range(x.size(1)-5,x.size(1)-1))
    multi = messages("D",2,1,0,0)+messages("D",2,1,1,0)[1:]
    multi_ids,multi_labels = encode(d,multi)
    assert sum(t!=-100 for t in multi_labels) == 8
    result = dict(torch=str(torch.__version__), python=platform.python_version(), seed=81,
                  vocab=tokens, parameters=sum(p.numel() for p in m.parameters()),
                  pretraining_records=len(records), ledger_pre=pre,
                  base_dev=book_judge(m,dev,tokens,2),
                  example=dict(turns=multi[:3], ids=x[0].tolist(),
                               labels=y[0].tolist(), logits_grad_positions=active,
                               manual=checked.item(), loss=score.item(),
                               user_token_grad=m.word.weight.grad[2].norm().item(),
                               multi_ids=multi_ids, multi_labels=multi_labels))
    print("start",len(tokens), result["parameters"],pre,result["base_dev"],flush=True)
    for label,lr,full in [("answer",.002,False),("all",.002,True),("small_lr",.0002,False)]:
        net = deepcopy(m)
        opt = torch.optim.AdamW(net.parameters(),lr=lr)
        best,history = -1,[]
        for ep in range(1,4):
            epoch(net,opt,(train[0],train[0]) if full else train,81+ep)
            scores = book_judge(net,dev,tokens,2)
            history.append(scores)
            if scores["exact"]>best:
                best,selected = scores["exact"],ep
                checkpoint = deepcopy(net)
        paired_scores, changes = paired_judge(checkpoint, paired)
        row = dict(lr=lr, dev=history, selected=selected,
                   test=book_judge(checkpoint,test,tokens,2),
                   wording=book_judge(checkpoint,wording,tokens,1),
                   paired=paired_scores, transitions=changes,
                   ledger=ledger_judge(checkpoint,d),
                   sample=judge(checkpoint,(x,y),tokens),
                   changed=sum(not torch.equal(p,q) for p,q in zip(m.parameters(),checkpoint.parameters())),
                   tensors=len(list(m.parameters())))
        result[label]=row
        print(label,row,flush=True)
    return result


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/train_book_8_1.py result.json")
    Path(sys.argv[1]).write_text(json.dumps(main(),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
