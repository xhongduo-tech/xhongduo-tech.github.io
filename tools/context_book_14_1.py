"""Controlled four-choice tasks inspired by RULER, not an official benchmark run."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


COLORS = ["red", "blue", "green", "yellow"]
SIZES = [256, 512, 1024, 2048, 4096]


def question(task, k):
    a, b, c, d = COLORS[k:]+COLORS[:k]
    if task == "lookup":
        return [f"The badge for event E7 is {a}."], "What color is the badge for event E7?"
    if task == "pair":
        return [f"The colors for E7 are {a} and {b}.",
                f"The colors for E9 are {c} and {a}."], "Which color do E7 and E9 have in common?"
    if task == "trace":
        return ["Event E7 uses the south hall.", "The south hall is named Birch.",
                f"The badge for Birch is {a}."], "What color is the badge for the hall used by E7?"
    assert task == "count"
    return [f"The vote for E7 is {x}." for x in [b, a, c, a, d, a]], (
        "Which color has the most votes for E7?")


def build(tok, n, task, pos, k, style):
    def enc(s):
        return tok.encode(s, add_special_tokens=False)

    facts, query = question(task, k)
    prefix = "Read the event log. Answer the question with one color.\n"
    suffix = "\n"+query+" Choose red, blue, green or yellow.\nAnswer:"
    stem = "The answer is"
    if style in ("stem", "rivals"):
        suffix = "\n"+query
        stem = {"lookup": "The badge for event E7 is", "pair": "The color E7 and E9 have in common is",
                "trace": "The badge for the hall used by E7 is", "count": "The color with the most votes for E7 is"}[task]
    left, right = tok.apply_chat_template(
        [{"role": "user", "content": "CUT_HERE"}],
        tokenize=False, add_generation_prompt=True).split("CUT_HERE")
    start = enc(left+prefix)
    end = enc(suffix+right+stem)
    rows = [enc(x+"\n") for x in facts]
    free = n-len(start)-len(end)-sum(map(len, rows))
    assert free > 0
    # Move only the evidence. Keep the distractor stream fixed for each size and task.
    rng = random.Random(1401)
    filler = []
    while len(filler) < free:
        title = rng.choice(["poetry", "fiction", "art", "music", "history"])
        filler += enc("A "+title+" workshop was added to the calendar.\n")
    filler = filler[:free]
    if style == "rivals":
        assert task == "lookup"
        # Replace filler without moving E7 or changing the prompt length.
        for j, event in enumerate(["E1", "E3", "E5"]):
            color = COLORS[(k+j+1) % 4]
            extra = enc(f"The badge for event {event} is {color}.\n")
            i = round([0.21, 0.34, 0.70][j]*free)
            assert not i <= round([0.12, 0.50, 0.88][pos]*free) < i+len(extra)
            filler[i:i+len(extra)] = extra
    ids = start[:]
    marks = []
    cursor = 0
    for j, row in enumerate(rows):
        fraction = [0.12, 0.50, 0.88][pos] + 0.18*((j+0.5)/len(rows)-0.5)
        i = round(fraction*free)
        ids.extend(filler[cursor:i])
        cursor = i
        marks.append(len(ids))
        ids.extend(row)
    ids += filler[cursor:]+end
    assert len(ids) == n
    return ids, marks


@torch.inference_mode()
def run(folder, out, style):
    digest = hashlib.sha256((folder/"model.safetensors").read_bytes()).hexdigest()
    assert digest == "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa").eval()
    choices = [tok.encode(" "+x, add_special_tokens=False) for x in COLORS]
    assert all(len(x) == 1 for x in choices), choices
    colors = [x[0] for x in choices]
    report = dict(model="HuggingFaceTB/SmolLM2-135M-Instruct", sha256=digest,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  max_positions=model.config.max_position_embeddings, colors=COLORS, ids=colors, rows=[])
    with out.open("x") as f:
        for n in SIZES:
            for task in ("lookup", "pair", "trace", "count"):
                if style == "rivals" and task != "lookup":
                    continue
                correct = 0
                for pos in range(3):
                    for k in range(4):
                        ids, marks = build(tok, n, task, pos, k, style)
                        logits = model(input_ids=torch.tensor([ids]), logits_to_keep=1,
                                       use_cache=False).logits[0, -1]
                        scores = logits[colors]
                        pred = scores.argmax().item()
                        correct += int(pred == k)
                        report["rows"].append([n, task, pos, k, marks, pred,
                                               logits.argmax().item(), [round(x, 5) for x in scores.tolist()]])
                print(n, task, correct, flush=True)
                f.seek(0)
                json.dump(report, f, ensure_ascii=False, separators=(",", ":"))
                f.write("\n")
                f.truncate()
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--style", choices=["choices", "stem", "rivals"], default="choices")
    args = parser.parse_args()
    run(args.folder, args.out, args.style)
