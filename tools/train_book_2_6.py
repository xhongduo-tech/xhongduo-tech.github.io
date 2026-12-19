"""MNIST, two learned affine maps. No nn.Module, optimizer, or torchvision."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from struct import unpack

import torch

SHA = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
}


def read(folder, name, n):
    raw = (folder/name).read_bytes()
    if sha256(raw).hexdigest() != SHA[name]:
        raise ValueError(name)
    data = gzip.decompress(raw)
    if "images" in name:
        assert unpack(">4I", data[:16]) == (2051, n, 28, 28)
        return torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8).reshape(n, 784)
    assert unpack(">2I", data[:8]) == (2049, n)
    labels = torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).long()
    assert labels.shape == (n,) and labels.max() < 10
    return labels


def forward(x, params):
    w1, b1, w2, b2 = params
    return (x @ w1 + b1).relu() @ w2 + b2


def loss(logits, y):
    gold = logits.gather(1, y[:, None]).squeeze(1)
    return (logits.logsumexp(dim=1)-gold).mean()


@torch.inference_mode()
def evaluate(x, y, params):
    scores = forward(x, params)
    pred = scores.argmax(1)
    return dict(correct=int(pred.eq(y).sum()), n=len(y), loss=loss(scores, y).item(),
                confusion=torch.bincount(y*10+pred, minlength=100).reshape(10, 10).tolist())


def train(folder):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(26)
    images = read(folder, "train-images-idx3-ubyte.gz", 60000)
    labels = read(folder, "train-labels-idx1-ubyte.gz", 60000)
    split = torch.randperm(len(labels))
    train_ids, val_ids = split[:55000], split[55000:]
    x = images.float()/255
    mean, sd = x[train_ids].mean(), x[train_ids].std(correction=0)
    x = (x-mean)/sd
    params = [torch.randn(784, 256)*(2/784)**0.5, torch.zeros(256),
              torch.randn(256, 10)*(1/256)**0.5, torch.zeros(10)]
    for p in params:
        p.requires_grad_()
    velocity = [torch.zeros_like(p) for p in params]
    best_correct = -1
    history = []
    for epoch in range(1, 13):
        lr = 0.025 if epoch <= 8 else 0.005
        total = 0.
        for batch in train_ids[torch.randperm(len(train_ids))].split(128):
            cost = loss(forward(x[batch], params), labels[batch])
            cost.backward()
            with torch.no_grad():
                for p, v in zip(params, velocity):
                    v.mul_(0.9).add_(p.grad)
                    p.add_(v, alpha=-lr)
                    p.grad = None
            total += float(cost.detach()) * len(batch)
        val = evaluate(x[val_ids], labels[val_ids], params)
        del val["confusion"]
        history.append(dict(epoch=epoch, lr=lr, train_loss=total/len(train_ids), validation=val))
        print(epoch, total/len(train_ids), val, flush=True)
        if val["correct"] > best_correct:
            best = [p.detach().clone() for p in params]
            best_correct = val["correct"]
            best_epoch = epoch
    test_x = read(folder, "t10k-images-idx3-ubyte.gz", 10000)
    test_y = read(folder, "t10k-labels-idx1-ubyte.gz", 10000)
    test = evaluate((test_x.float()/255-mean)/sd, test_y, best)
    assert sum(map(sum, test["confusion"])) == 10000
    return dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                seed=26, train_size=len(train_ids), mean=float(mean), sd=float(sd),
                parameters=sum(p.numel() for p in params), history=history,
                selected=best_epoch, test=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists")
    result = train(args.folder)
    print("best", result["selected"], "test", result["test"]["correct"])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
