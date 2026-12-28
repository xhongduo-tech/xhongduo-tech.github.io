#!/usr/bin/env python3
"""第 3.11 章，两份增强视图的对比学习与冻结特征的岭回归探测。
python tools/make_figs_3_11.py cifar-10-binary.tar.gz
追加 --shift-pairs，使用错位搭档做对照，只打印结果，不重绘原图。
Python 3.12，PyTorch 2.16.0，CPU 单线程。数据 https://www.cs.toronto.edu/~kriz/cifar.html
"""
import argparse
import hashlib
import tarfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[1] / "content/book/3-11/figs"
BATCH, TAU, STEPS = 60, .2, [0, 2, 8, 16, 32]


def load(path):
    with tarfile.open(path, "r|gz") as stream:
        for obj in stream:
            if obj.name == "cifar-10-batches-bin/data_batch_1.bin" and obj.isfile():
                data = stream.extractfile(obj).read(1500*3073)
                break
        else:
            raise ValueError("请使用原版二进制归档")
    if hashlib.sha256(data).hexdigest() != "1a897df19eda87a41823c083ed615fccb25feb72d5dc5ef4ad0caf26c5aad7c5":
        raise ValueError("前 1500 行与指定数据不符")
    rows = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(1500, -1)
    x = F.avg_pool2d(rows[:, 1:].float().reshape(-1, 3, 32, 32)/255, 2)
    return x, rows[:, 0].long()


def view(x):
    # 每张图独立随机平移、翻转，调整亮度与色彩。
    n = len(x)
    windows = F.pad(x, (2, 2, 2, 2), mode="reflect").unfold(2, 16, 1).unfold(3, 16, 1)
    crops = windows[torch.arange(n), :, torch.randint(5, (n,)), torch.randint(5, (n,))]
    flip = torch.rand(n, 1, 1, 1) < .5
    crops = torch.where(flip, crops.flip(3), crops)
    gain = .7+.6*torch.rand(n, 3, 1, 1)
    bias = .2*(torch.rand(n, 1, 1, 1)-.5)
    return (crops*gain+bias).clamp(0, 1)


def targets(shift_pairs):
    i = torch.arange(BATCH)
    if shift_pairs:
        # 首组 i ↔ 次组 i+1（循环）。保留一一配对，不消耗额外随机数。
        return torch.cat([BATCH + (i+1) % BATCH, (i-1) % BATCH])
    return torch.cat([BATCH + i, i])


def contrast(z, target):
    z = F.normalize(z, dim=1)
    scores = z @ z.T / TAU
    scores.fill_diagonal_(-torch.inf)
    return F.cross_entropy(scores, target)


@torch.no_grad()
def probe(net, x, labels):
    net.eval()
    h = torch.cat([net(a) for a in x.split(100)]).double()
    train = h[:1200]
    scale = train.std(0, correction=0)
    features = (h-train.mean(0))/scale.clamp_min(1e-8)
    target = F.one_hot(labels[:1200], 10).double()
    f = features[:1200]
    w = torch.linalg.solve(f.T @ f + 12*torch.eye(f.shape[1]), f.T @ (target-target.mean(0)))
    logits = features[1200:] @ w + target.mean(0)
    return int((logits.argmax(1) == labels[1200:]).sum())


def train(seed, x, labels, *, shift_pairs=False):
    torch.manual_seed(seed)
    layers = []
    incoming = 3
    for outgoing in (24, 48, 64):
        layers.extend([nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(outgoing), nn.ReLU()])
        incoming = outgoing
    net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))
    opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=.002)
    target = targets(shift_pairs)
    assert torch.equal(target[target], torch.arange(2*BATCH))
    assert not torch.any(target == torch.arange(2*BATCH))
    if shift_pairs:
        assert not torch.any(target == targets(False))
    # 同一网络的未训练对照也用训练图校准 BN，不用标签。
    with torch.no_grad():
        net.train()
        for batch in x[:1200].split(BATCH):
            net(batch)
    results = [probe(net, x, labels)]
    print(seed, 0, "未训练", results[0], flush=True)
    for epoch in range(1, STEPS[-1]+1):
        net.train()
        loss_sum = 0.
        for ix in torch.randperm(1200).split(BATCH):
            batch = x[ix]
            loss = contrast(head(net(torch.cat([view(batch), view(batch)]))), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
        if epoch in STEPS:
            results.append(probe(net, x, labels))
            print(seed, epoch, round(loss_sum/(1200//BATCH), 5), results[-1], flush=True)
    return results


def draw(values):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 338" style="min-width:0" '
             'role="img" aria-label="三次线性探测在验证集上的正确张数">']

    def label(x, y, value):
        lines.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{value}</text>')

    upper = 10+10*(max(map(max, values))//10)
    lower = max(0, 10*(min(map(min, values))//10)-10)
    y = lambda v: 268-198*(v-lower)/(upper-lower)
    for level in (lower, (lower+upper)/2, upper):
        lines.append(f'<path d="M83 {y(level)}H708" class="axis"/>')
        label(38, y(level)+10, int(level))
    for i, epoch in enumerate(STEPS):
        label(143+i*125, 320, f"{epoch}轮")
    for index, (counts, color) in enumerate(zip(values, ("mk-b","mk-w","mk-a"))):
        lines.append(f'<circle cx="{130+index*190}" cy="25" r="10" class="{color}"/>')
        label(202+index*190, 36, f"种子{index}")
        for i, v in enumerate(counts):
            lines.append(f'<circle cx="{120+i*125+index*23}" cy="{y(v)}" r="10" class="{color}"/>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.svg").write_text("".join(lines)+"</svg>\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--shift-pairs", action="store_true",
                        help="将第二组视图的搭档编号循环错开一张，打印对照成绩")
    args = parser.parse_args()
    torch.set_num_threads(1)
    X, y = load(args.archive)
    print("训练多数类", int(y[:1200].bincount().argmax()),
          "验证判对", int((y[1200:] == y[:1200].bincount().argmax()).sum()))
    outcomes = [train(seed, X, y, shift_pairs=args.shift_pairs) for seed in (0, 1, 2)]
    if not args.shift_pairs:
        draw(outcomes)
