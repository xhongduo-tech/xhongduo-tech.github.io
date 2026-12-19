#!/usr/bin/env python3
"""生成 MNIST 手写数字，与第 3.10 章图表对应。CPU 单线程，Python 3.12 / PyTorch 2.16.0。
python tools/make_figs_3_10.py /path/to/mnist
目录中应有 train-images-idx3-ubyte.gz 和 train-labels-idx1-ubyte.gz。
发行文件见 https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py
"""
import argparse
import gzip
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[1] / "content/book/3-10/figs"
D, Z, STEPS = 196, 16, 50
N, B, SAMPLES, EPOCHS = 12800, 128, 1024, 64


def load(root):
    def read(name, digest, offset):
        raw = (root / name).read_bytes()
        if hashlib.md5(raw).hexdigest() != digest:
            raise ValueError(f"请核对 MNIST 文件 {name}")
        return torch.frombuffer(bytearray(gzip.decompress(raw)), offset=offset, dtype=torch.uint8)

    x = read("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", 16)
    y = read("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", 8)
    x = x.reshape(60000, 1, 28, 28)[:N+SAMPLES].float()/255
    x = F.avg_pool2d(x, 2).reshape(-1, D)
    return x[:N], y[:N].long(), x[N:], y[N:N+SAMPLES].long()


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 2*Z))
        self.dec = nn.Sequential(nn.Linear(Z, 256), nn.ReLU(), nn.Linear(256, D))

    def loss(self, x):
        mu, logvar = self.enc(x).chunk(2, 1)
        z = mu + (.5*logvar).exp()*torch.randn_like(mu)
        distortion = F.binary_cross_entropy_with_logits(self.dec(z), x, reduction="none")
        kl = .5*(mu.square()+logvar.exp()-logvar-1)
        return (distortion.sum(1)+kl.sum(1)).mean()

    def sample(self):
        return self.dec(torch.randn(SAMPLES, Z)).sigmoid()


class DDPM(nn.Module):
    def __init__(self):
        super().__init__()
        # 索引 0 表示原图。余弦日程的最后一个 beta 截到 .999。
        u = torch.linspace(0, 1, STEPS+1, dtype=torch.float64)
        f = torch.cos((u+.008)/1.008*math.pi/2).square()
        self.beta = torch.cat([torch.zeros(1), (1-f[1:]/f[:-1]).clamp(max=.999).float()])
        self.bar = (1-self.beta).cumprod(0)
        self.time = nn.Embedding(STEPS+1, 64)
        self.model = nn.Sequential(nn.Linear(D+64, 512), nn.SiLU(),
                                   nn.Linear(512, 512), nn.SiLU(),
                                   nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, D))

    def predict(self, x, t):
        return self.model(torch.cat([x, self.time(t)], 1))

    def loss(self, x):
        t = torch.randint(1, STEPS+1, (len(x),))
        a = self.bar[t, None]
        eps = torch.randn_like(x)
        xt = a.sqrt()*(2*x-1)+(1-a).sqrt()*eps
        return F.mse_loss(self.predict(xt, t), eps)

    def sample(self):
        x = torch.randn(SAMPLES, D)
        for t in range(STEPS, 0, -1):
            b, a, prev = self.beta[t], self.bar[t], self.bar[t-1]
            eps = self.predict(x, torch.full((SAMPLES,), t))
            clean = ((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1, 1)
            mean = (prev.sqrt()*b*clean+(1-b).sqrt()*(1-prev)*x)/(1-a)
            variance = b*(1-prev)/(1-a)
            x = mean + variance.sqrt()*torch.randn_like(x) if t > 1 else mean
        return (x+1)/2


def classifier(train, labels, valid, truth):
    torch.manual_seed(8)
    judge = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 32),
                          nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.Adam(judge.parameters(), lr=.003)
    for _ in range(8):
        for ix in torch.randperm(N).split(B):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(judge(train[ix]), labels[ix]).backward()
            opt.step()
    judge.eval().requires_grad_(False)
    print("验证图中分对", int((judge(valid).argmax(1) == truth).sum()), "/", SAMPLES)
    return judge


def summarize(judge, images):
    p, digits = judge(images).softmax(1).max(1)
    return int((p >= .9).sum()), torch.bincount(digits, minlength=10).tolist()


def run(cls, seed, train, valid, judge):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = cls()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    print(cls.__name__, "种子", seed, "参数", sum(p.numel() for p in net.parameters()))
    for epoch in range(1, EPOCHS+1):
        net.train()
        for ix in torch.randperm(N, generator=order).split(B):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(train[ix])
            if not torch.isfinite(loss):
                raise ValueError("训练损失异常")
            loss.backward()
            opt.step()
        if epoch in (1, 4, 8, 16, 64):
            # 验证噪声与抽样不改变下一次训练时的随机数流。
            net.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(77)
                print("轮次、验证损失", epoch, round(float(net.loss(valid)), 5), flush=True)
                if epoch in (16, 64):
                    torch.manual_seed(21)
                    generated = net.sample()
                    print("生成样本，置信度达九成的数量与预测分布",
                          summarize(judge, generated), flush=True)
                    if epoch == 16:
                        first = generated[:6].clone()
    return first


def draw(rows):
    # 为读者展示未经挑选的前六张，图中亮度量化为八级以减小 SVG 大小。
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 470" style="min-width:0" '
             'role="img" aria-label="两种初始化下 VAE 和 DDPM 各自生成的前六张数字">']
    for i, (label, batch) in enumerate(rows):
        y = 16+112*i
        model, seed = label.split()
        for text, dy in ((model, 41), (f"种子{seed}", 80)):
            parts.append(f'<text x="61" y="{y+dy}" class="tc" style="font-size:32px">{text}</text>')
        for j, digits in enumerate(batch):
            x = 122+99*j
            parts.append(f'<rect x="{x}" y="{y}" width="91" height="91" class="axis"/>')
            paths = [[] for _ in range(8)]
            for k, value in enumerate(digits.clamp(0, 1).mul(7).round().int().tolist()):
                r, c = divmod(k, 14)
                if value:
                    paths[value].append(f"M{c} {r}h1v1h-1Z")
            for v in range(1, 8):
                if paths[v]:
                    d = "".join(paths[v])
                    parts.append(f'<path transform="translate({x} {y}) scale(6.5)" '
                                 f'd="{d}" class="mk-b" opacity="{v/7:.3f}"/>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digits.svg").write_text("".join(parts)+"</svg>\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    X, y, Xv, yv = load(args.folder)
    check = classifier(X, y, Xv, yv)
    print("真实图，置信度达九成的数量与预测分布", summarize(check, Xv))
    grid = []
    for model in [VAE, DDPM]:
        for init in [0, 1]:
            grid.append((f"{model.__name__} {init}", run(model, init, X, Xv, check)))
    draw(grid)
