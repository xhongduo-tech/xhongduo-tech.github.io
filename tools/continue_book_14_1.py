"""固定交集题 60 条。比较受限选择、首词与贪心续写的首个颜色。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from context_book_14_1 import build, COLORS


@torch.inference_mode()
def run(folder, out):
    root = Path(__file__).resolve().parents[1]
    old = json.loads((root / "docs/experiments/14-1/stem.json").read_text())
    assert sha256((folder / "model.safetensors").read_bytes()).hexdigest() == old["sha256"]
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa").eval()
    pattern = re.compile(r"\b(" + "|".join(COLORS) + r")\b", re.I)
    rows = []
    for n, task, pos, truth, marks, choice, first, _ in old["rows"]:
        if task != "pair":
            continue
        ids, actual = build(tok, n, task, pos, truth, "stem")
        assert marks == actual
        x = torch.tensor([ids])
        generated = []
        cache = None
        for _ in range(16):
            output = model(input_ids=x, past_key_values=cache, logits_to_keep=1, use_cache=True)
            cache = output.past_key_values
            x = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(x.item())
            if generated[-1] == tok.eos_token_id:
                break
        assert generated[0] == first
        text = tok.decode(generated, skip_special_tokens=True)
        hits = [w.lower() for w in pattern.findall(text)]
        rows.append(dict(length=n, position=pos, truth=COLORS[truth], choice=COLORS[choice],
                         first=first, tokens=generated, text=text, colors=hits,
                         ended=generated[-1] == tok.eos_token_id))
    assert len(rows) == 60
    with out.open("x") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.folder, args.out)
