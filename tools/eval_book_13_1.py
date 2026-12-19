"""13.1, CPU. Fit only the last decoder block with a four-way, single-token loss."""
import argparse
import copy
import json
import os
import random
from collections import Counter
from pathlib import Path

from eval_book import FILES, MODEL, REV, materialize

os.environ["OMP_NUM_THREADS"] = "2"

# The year is the initial arXiv posting year encoded in the identifier, not a conference date.
PAPERS = [
    ("Adam", "1412.6980"), ("Adafactor", "1804.04235"), ("Shampoo", "1802.09568"),
    ("Sophia", "2305.14342"), ("Symbolic Discovery of Optimization Algorithms", "2302.06675"),
    ("Neural Tangent Kernel", "1806.07572"), ("Tensor Programs V", "2203.03466"),
    ("Sharpness-Aware Minimization", "2010.01412"), ("MiniCPM", "2404.06395"),
    ("FP8 Formats for Deep Learning", "2209.05433"), ("Microscaling Data Formats", "2310.10537"),
    ("PaperBench", "2504.01848"), ("MLE-bench", "2410.07095"), ("RE-Bench", "2411.15114"),
    ("LiveBench", "2406.19314"), ("LiveCodeBench", "2403.07974"),
    ("Computational Optimal Transport", "1803.00567"), ("Language Modeling Is Compression", "2309.10668"),
    ("On Variational Bounds of Mutual Information", "1905.06922"), ("Muon is Scalable", "2502.16982"),
]
LETTERS = "ABCD"


def dataset(training, rotation=0):
    rng = random.Random(61 if training else 34)
    rows, index = [], {}
    for i in range(120 if training else 100):
        lookup = ("Practice" if training else "Orchid") + f"-{(i*37+13)%137:03d}"
        if not training and i < 20:
            key, ident = PAPERS[i]
            value = 2000 + int(ident[:2])
            options = [str(value), str(value-1), str(value+1)]
            kind, field = "paper", "first arXiv year"
            source = "https://arxiv.org/abs/"+ident
        else:
            key, source = lookup, "synthetic"
            kind = ("shelf" if i < 60 else "citation" if i < 80 else "missing") if not training else "practice"
            field = "source ID" if (kind == "citation" or (training and i % 3 == 1)) else "shelf"
            prefix = "R" if field == "source ID" else "S"
            options = [prefix+str(v) for v in rng.sample(range(100, 999), 3)]
        truth = options[0]
        rng.shuffle(options)
        options = options[rotation:]+options[:rotation]
        options.append("unknown")
        if kind != "missing":
            index[key] = f"{key} | {field}: {truth}"
        rows.append(dict(id=i, kind=kind, key=key, field=field, source=source,
                         options=options, gold=LETTERS[options.index(truth)] if key in index else "D"))
    return rows, index


def prompt(row, doc):
    answers = " ".join(f"{k}. {v}" for k, v in zip(LETTERS, row["options"]))
    return (f"Record: {doc}\nWhat is the {row['field']} for {row['key']}?\n"
            f"{answers}\nAnswer with one letter. If uncertain, use D.\nAnswer:")


def report(records, rotation=0):
    test, store = dataset(False, rotation)
    if len(records) != 400:
        raise ValueError("expected 400 results")
    for arm in ("answer", "abstain"):
        for retrieve in (False, True):
            group = [r for r in records if r["arm"] == arm and r["retrieve"] == retrieve]
            if sorted(r["id"] for r in group) != list(range(100)):
                raise ValueError("missing or duplicated item")
            for r in group:
                item, scores = test[r["id"]], r["scores"]
                doc = store.get(item["key"], "none") if retrieve else "none"
                if (any(r[k] != v for k,v in item.items()) or r["doc"] != doc
                        or len(scores) != 4 or not all(0 <= s <= 1 for s in scores)
                        or abs(sum(scores)-1) > 1e-6
                        or scores[LETTERS.index(r["chosen"])] != max(scores)):
                    raise ValueError(f"invalid result for {arm} {retrieve} {r['id']}")
            def label(r):
                if r["chosen"] == "D":
                    return "proper" if r["gold"] == "D" else "miss"
                return "correct" if r["gold"] == r["chosen"] else "wrong"
            print(arm, retrieve, Counter(label(r) for r in group))
            for kind in ("paper", "shelf", "citation", "missing"):
                print("  ", kind, Counter(label(r) for r in group if r["kind"] == kind))


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    for name in FILES:
        if name.startswith("SmolLM2-135M/"):
            materialize(args.cache, name, f"https://huggingface.co/{MODEL}/resolve/{REV}/{Path(name).name}", args.offline)
    root = args.cache/"SmolLM2-135M"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    net = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float32)
    net.requires_grad_(False)
    last = net.model.layers[-1]
    initial = copy.deepcopy(last.state_dict())
    last.requires_grad_(True)
    labels = [tok.encode(" "+letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(ids) == 1 for ids in labels)
    label_ids = [ids[0] for ids in labels]
    head = net.get_output_embeddings().weight[label_ids].detach()

    def logits(texts):
        batch = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        pos = batch.attention_mask.sum(1)-1
        vec = net.model(**batch, use_cache=False).last_hidden_state[torch.arange(len(texts)), pos]
        return vec @ head.T

    train, books = dataset(True)
    test, store = dataset(False, args.rotation)
    assert not set(books).intersection(r["key"] for r in test)
    config = dict(model=MODEL, revision=REV, torch=torch.__version__, transformers=transformers.__version__,
                  trainable=sum(p.numel() for p in last.parameters()), label_ids=label_ids,
                  batch=8, epochs=3, lr=0.0001, train_size=len(train))
    results = []
    for arm in ("answer", "abstain"):
        last.load_state_dict(initial)
        opt = torch.optim.AdamW(last.parameters(), lr=config["lr"], weight_decay=0)
        net.train()
        torch.manual_seed(0)
        rng = random.Random(75)
        order = list(range(len(train)))
        # Fixed count and order. Replace 30 supported examples by missing-evidence cases.
        for epoch in range(config["epochs"]):
            rng.shuffle(order)
            for offset in range(0, len(order), config["batch"]):
                texts, targets = [], []
                for j in order[offset:offset+config["batch"]]:
                    r = train[j]
                    masked = arm == "abstain" and j % 4 == 0
                    texts.append(prompt(r, "none" if masked else books[r["key"]]))
                    targets.append(3 if masked else LETTERS.index(r["gold"]))
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(logits(texts), torch.tensor(targets))
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(last.parameters(), 1.)
                opt.step()
            print(arm, epoch, float(loss.detach()), flush=True)
        net.eval()
        with torch.inference_mode():
            for retrieve in (False, True):
                for offset in range(0, len(test), config["batch"]):
                    block = test[offset:offset+config["batch"]]
                    docs = [store.get(r["key"], "none") if retrieve else "none" for r in block]
                    texts = [prompt(r, d) for r, d in zip(block, docs)]
                    probs = logits(texts).softmax(-1)
                    assert torch.isfinite(probs).all()
                    for r, doc, scores in zip(block, docs, probs):
                        results.append(dict(**r, arm=arm, retrieve=retrieve, doc=doc,
                                            scores=[round(float(v), 7) for v in scores],
                                            chosen=LETTERS[int(scores.argmax())]))
    report(results, args.rotation)
    config["rotation"] = args.rotation
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(config=config, records=results), f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"book-12-4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--rotation", type=int, choices=(0,1,2), default=0,
                        help="left-shift test options A/B/C only, keeping unknown fixed")
    args = parser.parse_args()
    if args.report:
        data = json.loads(args.out.read_text())
        report(data["records"], data["config"].get("rotation", 0))
    else:
        run(args)
