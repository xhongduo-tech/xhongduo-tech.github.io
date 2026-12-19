#!/usr/bin/env python3
"""复现第 3.8 章。冻结已在 CIFAR-10 训练过的公开 ResNet-18，重训线性头，绘制核、响应和 Grad-CAM。

python tools/make_figs_3_8.py cifar-10-binary.tar.gz pytorch_model.bin
CPU, PyTorch 2.16.0, NumPy 2.3.5. 仅使用指定发行版的数据和参数。
数据 https://www.cs.toronto.edu/~kriz/cifar.html
权重 https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/ccacbae365101b9bfa45e1f17f4acac30c2601b2/pytorch_model.bin
"""
import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[1] / "content/book/3-8/figs"
CHECKPOINT = "f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a"
ARCHIVE = "c32a1d4ab5d03f1284b67883e8d87530"


def images(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ARCHIVE:
            raise ValueError("请检查多伦多大学 CIFAR-10 二进制归档的版本")
    groups = []
    with tarfile.open(path, "r:gz") as archive:
        for filename, n in (("data_batch_1.bin", 1200), ("test_batch.bin", 10000)):
            part = archive.getmember("cifar-10-batches-bin/" + filename)
            if not part.isfile():
                raise ValueError(filename)
            raw = archive.extractfile(part).read(n * 3073)
            rows = np.frombuffer(raw, np.uint8).reshape(n, 3073)
            X = torch.tensor(rows[:, 1:].reshape(n, 3, 32, 32), dtype=torch.float32)
            y = torch.tensor(rows[:, 0], dtype=torch.long)
            mean = torch.tensor([.4914, .4822, .4465])[:, None, None]
            std = torch.tensor([.2023, .1994, .2010])[:, None, None]
            groups.append(((X/255 - mean) / std, y))
    return groups


class Block(nn.Module):
    def __init__(self, before, after, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(before, after, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(after)
        self.conv2 = nn.Conv2d(after, after, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(after)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(before, after, 1, stride, bias=False), nn.BatchNorm2d(after))

    def forward(self, x):
        branch = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.downsample(x) + self.bn2(self.conv2(branch)))


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        for i, width in enumerate([64, 128, 256, 512], 1):
            stride = 1 if i == 1 else 2
            setattr(self, f"layer{i}", nn.Sequential(
                Block(width//stride, width, stride), Block(width, width, 1)))
        self.fc = nn.Linear(512, 10)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        features = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        return h, features


@torch.no_grad()
def extract(net, X):
    return torch.cat([net(batch)[1].mean((2, 3)) for batch in X.split(64)])


def train_head(H, y):
    torch.manual_seed(0)
    head = nn.Linear(512, 10)
    opt = torch.optim.SGD(head.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    for epoch in range(50):
        for ix in torch.randperm(len(y)).split(60):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(H[ix]), y[ix])
            loss.backward()
            opt.step()
        schedule.step()
        if epoch in (0, 9, 49):
            print("轮次、训练判对数", epoch+1, int((head(H).argmax(1) == y).sum()))
    return head.eval()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    (X, y), (test, labels) = images(args.archive)
    net = ResNet18()
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("权重文件与指定发行版不一致")
        f.seek(0)
        net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    net.requires_grad_(False).eval()
    print("训练头之前，提取 1200 张图的特征", flush=True)
    head = train_head(extract(net, X), y)
    print("冻结两套分类器，开始验收", flush=True)
    features = extract(net, test)
    for name, model in [("公开头", net.fc), ("重训头", head)]:
        pred = model(features).argmax(1)
        print(name, "正确数", int((pred == labels).sum()), "分母", len(labels))
    first, last = net(test[:1])
    last.requires_grad_(True)
    scores = head(last.mean((2, 3)))
    category = int(scores[0].argmax())
    grad, = torch.autograd.grad(scores[0, category], last)
    alpha = grad.mean((2, 3), keepdim=True)
    cam = F.relu((alpha*last).sum(1))[0]
    print("第 0 张的真实标签、预测、首层与末层形状", int(labels[0]), category, first.shape, last.shape)
    idx = int(first[0].amax((1, 2)).argmax())
    print("第 0 个通道峰值", float(first[0, 0].max()))
    print("峰值最高的通道", idx, net.conv1.weight[idx])
    print("响应范围", float(first[0, idx].min()), float(first[0, idx].max()))
    print("热图", cam)
    draw(net.conv1.weight[idx].numpy(), F.avg_pool2d(first, 2)[0, idx].numpy(),
         cam.detach().numpy())


def draw(kernel, first, cam):
    def grid(values, left, top, cell, maximum):
        for (i, j), a in np.ndenumerate(values):
            opacity = abs(float(a)) / maximum if maximum else 0
            color = "mk-w" if a < 0 else "mk-b"
            items.append(f'<rect x="{left+j*cell}" y="{top+i*cell}" width="{cell-1}" '
                         f'height="{cell-1}" class="{color}" opacity="{opacity:.4f}"/>')
        items.append(f'<rect x="{left}" y="{top}" width="{cell*values.shape[1]}" '
                     f'height="{cell*values.shape[0]}" class="axis"/>')

    def text(x, y, label):
        items.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{label}</text>')

    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 342" '
             'style="min-width:0" role="img" aria-label="峰值最高的通道对应卷积核的三张权重表、首层响应与预测类别的热图">']
    for k, color in enumerate(["R", "G", "B"]):
        text(36, 87+87*k, color)
        grid(kernel[k], 61, 43+87*k, 24, abs(kernel).max())
    grid(first, 180, 65, 14, first.max())
    grid(cam, 460, 65, 56, cam.max())
    for x, title in [(85, "卷积核"), (292, "第一层响应"), (572, "Grad-CAM")]:
        text(x, 28, title)
    text(292, 326, "16 × 16")
    text(572, 326, "4 × 4")
    items.append("</svg>\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "filters.svg").write_text("".join(items), encoding="utf-8")


if __name__ == "__main__":
    run()
