"""Local GPT-2 small IOI study. Only public weights and synthetic sentences."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path


SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
SETS = [
    ("When {} and {} went to the store, {} gave a book to",
     [("Mary", "John"), ("Alice", "Bob"), ("Kate", "James"), ("Tom", "Anna")]),
    ("After {} and {} visited the park, {} handed a letter to",
     [("Sarah", "David"), ("Mark", "Emily"), ("Peter", "Jane"), ("Paul", "Lucy")]),
]


def examples(tok, template, pairs):
    import torch
    texts, swaps, labels = [], [], []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            for receiver, giver in ((x, y), (y, x)):
                texts.append(template.format(x, y, giver))
                swaps.append(template.format(x, y, receiver))
                labels.append([receiver, giver])
    ids = tok(texts, return_tensors="pt").input_ids
    changed = tok(swaps, return_tensors="pt").input_ids
    targets = torch.tensor([[tok.encode(" " + name)[0] for name in row] for row in labels])
    assert all(len(tok.encode(" " + name)) == 1 for row in labels for name in row)
    assert (ids.ne(changed).sum(1) == 1).all()
    assert torch.equal(ids[ids != changed], targets[:, 1])
    assert torch.equal(changed[ids != changed], targets[:, 0])
    return texts, ids, changed, targets


def point(layer):
    return f"blocks.{layer}.attn.hook_z"


def summarize(x):
    return dict(mean=round(float(x.mean()), 6),
                positive=int((x > 0).sum()),
                scores=[round(float(z), 6) for z in x])


def measure(bridge, tok, dataset, selected=None):
    import torch
    texts, good, bad, targets = examples(tok, *dataset)
    idx = torch.arange(len(texts))

    def diff(logits):
        final = logits[:, -1]
        return final[idx, targets[:, 0]] - final[idx, targets[:, 1]]

    def run(ids):
        logits, cache = bridge.run_with_cache(ids, names_filter=[point(i) for i in range(12)])
        return diff(logits), [cache[point(i)][:, -1].clone() for i in range(12)]

    normal, clean = run(good)
    corrupt, flipped = run(bad)
    assert clean[0].shape == (len(texts), 12, 64)
    assert torch.allclose(normal.reshape(-1, 2).flip(1).flatten(), -corrupt, atol=1e-4)

    def intervene(group, inputs, source, pos=-1):
        def build(layer):
            heads = [h for l, h in group if l == layer]

            def patch(z, hook):
                out = z.clone()
                if source is None:
                    out[:, pos, heads] = 0
                else:
                    out[:, pos, heads] = source[layer][:, heads]
                return out
            return point(layer), patch

        hooks = [build(l) for l in sorted({l for l, _ in group})]
        return diff(bridge.run_with_hooks(inputs, fwd_hooks=hooks))

    scan = []
    if selected is None:
        for layer in range(12):
            for head in range(12):
                effect = intervene([(layer, head)], bad, clean) - corrupt
                scan.append(dict(layer=layer, head=head, **summarize(effect)))
            print("layer", layer, flush=True)
        best = sorted(scan, key=lambda row: -row["mean"])[:3]
        selected = [(r["layer"], r["head"]) for r in best]
    same = intervene(selected, bad, flipped)
    assert torch.allclose(same, corrupt, atol=1e-4)
    # Place the same perturbation on each single head, and on all three together.
    gains = [intervene([pair], bad, clean) - corrupt for pair in selected]
    restored = intervene(selected, bad, clean)
    reverse = intervene(selected, good, flipped)
    zero = intervene(selected, good, None)
    joint = restored - corrupt
    metrics = dict(normal=normal, swapped=corrupt, patched=restored,
                   joint_gain=joint, reverse=reverse, zeroed=zero,
                   sum_single_gains=sum(gains), joint_minus_sum=joint-sum(gains),
                   identity_error=same-corrupt)
    return dict(sentences=texts, selected=selected, single_gains=list(map(summarize, gains)),
                scan=scan, **{k: summarize(v) for k, v in metrics.items()})


def validate(data):
    """Check identities on rounded scores. No model or tensor library needed."""
    scan = data["search"]["scan"]
    ranks = sorted(scan, key=lambda h: -h["mean"])
    coords = [(row["layer"], row["head"]) for row in ranks]
    assert sorted(coords) == [(i, j) for i in range(12) for j in range(12)]
    for key in ("search", "held_out"):
        row = data[key]
        assert [tuple(h) for h in row["selected"]] == coords[:3], key
        assert len(row["sentences"]) == 16 and len(row["single_gains"]) == 3
        for field, record in row.items():
            if not isinstance(record, dict):
                continue
            scores = record["scores"]
            assert len(scores) == 16
            assert abs(record["mean"] - sum(scores)/16) < 2e-6, (key, field)
            # A small positive value can round to 0 at six decimal places.
            assert sum(s > 0 for s in scores) <= record["positive"] <= sum(s >= 0 for s in scores)
        for i in range(16):
            single = sum(head["scores"][i] for head in row["single_gains"])
            gain = row["patched"]["scores"][i] - row["swapped"]["scores"][i]
            assert abs(gain - row["joint_gain"]["scores"][i]) < 3e-6, (key, i)
            assert abs(single - row["sum_single_gains"]["scores"][i]) < 4e-6, (key, i)
            assert abs(gain-single - row["joint_minus_sum"]["scores"][i]) < 5e-6, (key, i)


def report(data):
    validate(data)
    for key in ("search", "held_out"):
        a = data[key]
        print(key, a["selected"])
        for name in ("normal", "swapped", "patched", "joint_gain", "reverse", "zeroed",
                     "sum_single_gains", "joint_minus_sum", "identity_error"):
            print(name, a[name]["mean"], a[name]["positive"])
        print("single", [z["mean"] for z in a["single_gains"]])
        print("first", a["sentences"][0], [a[k]["scores"][0] for k in ("normal", "swapped", "patched")])
    assert len(data["search"]["scan"]) == 144 and not data["held_out"]["scan"]
    assert data["search"]["selected"] == data["held_out"]["selected"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path,
                   default=Path(__file__).resolve().parents[1]/"docs/experiments/13-4/ioi.json")
    args = p.parse_args()
    if args.model is None:
        report(json.loads(args.report.read_text()))
        return
    if not args.out or args.out.exists():
        p.error("choose a new --out file")
    with (args.model / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    import torch
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoTokenizer, GPT2LMHeadModel

    torch.set_grad_enabled(False)
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    hf = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True,
                                        use_safetensors=True).eval()
    ids = examples(tok, *SETS[0])[1]
    ref = hf(ids).logits
    bridge = TransformerBridge.boot_transformers("gpt2", hf_model=hf, tokenizer=tok, device="cpu")
    bridge.eval()
    error = float((bridge(ids) - ref).abs().max())
    assert error < 0.001, error
    del ref
    search = measure(bridge, tok, SETS[0])
    held = measure(bridge, tok, SETS[1], search["selected"])
    data = dict(versions={k: version(k) for k in ("torch", "transformers", "transformer-lens")},
                sha256=SHA, max_logit_error=error, search=search, held_out=held)
    report(data)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
