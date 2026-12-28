"""Post-hoc crossing of names and templates. Read the original locked selection."""
from pathlib import Path
import argparse
import hashlib
import json

import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer, GPT2LMHeadModel
from eval_book_13_4 import SETS, SHA, measure


def by_position(row):
    scores = row["patched"]["scores"]
    return [sum(v > 0 for v in scores[offset::2]) for offset in (0, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new --out file")
    with (args.model/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    previous = json.loads((Path(__file__).resolve().parents[1]/"docs/experiments/13-4/ioi.json").read_text())
    selected = previous["search"]["selected"]
    assert selected == previous["held_out"]["selected"]
    torch.set_grad_enabled(False)
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    hf = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True,
                                         use_safetensors=True).eval()
    bridge = TransformerBridge.boot_transformers("gpt2", hf_model=hf, tokenizer=tok, device="cpu")
    bridge.eval()
    data = {}
    for template in range(2):
        for names in range(2):
            row = measure(bridge, tok, (SETS[template][0], SETS[names][1]), selected)
            if template == names:
                expected = previous[("search", "held_out")[template]]
                assert by_position(row) == by_position(expected)
            data[f"template{template}_names{names}"] = row
            print(template, names, row["normal"]["positive"], row["patched"]["positive"],
                  by_position(row), row["patched"]["mean"])
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
