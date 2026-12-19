"""All GPT-2 token paths for a two-letter uppercase suffix followed by EOS."""
from hashlib import file_digest
import json
from pathlib import Path
import sys
import math

import tokenizers
import torch
from make_figs_5_1 import SHA, GPT2Config, GPT2LMHeadModel, parameters, manual


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    for name, digest in SHA.items():
        with (folder / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected file for {name}")
    tok = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    cfg = GPT2Config.from_json_file(str(folder/"config.json"))
    weights, _ = parameters(cfg, folder)
    eos = cfg.eos_token_id
    table = tok.get_vocab()
    assert len(table) == cfg.vocab_size
    cfg._attn_implementation = "eager"
    reference = GPT2LMHeadModel(cfg).eval().double()
    reference.transformer.load_state_dict(weights, strict=True)
    assert reference.lm_head.weight.data_ptr() == reference.transformer.wte.weight.data_ptr()
    rows = []
    for prompt in ("A", "AB", "The code is:"):
        prefix = tok.encode(prompt).ids
        for suffix in ("BC", "CD", "AB", "OK", "NY", "US", "ID"):
            if suffix not in table:
                continue
            # GPT-2 represents each ASCII uppercase byte with that same character.
            # All non-EOS tokens emit at least one byte. No cleanup or normalization.
            paths = [[table[suffix]], [table[c] for c in suffix]]
            assert paths[0] == tok.encode(suffix).ids
            assert all(tok.decode(t, skip_special_tokens=False)==suffix for t in paths)
            batch = torch.tensor([prefix + paths[0] + [eos], prefix + paths[1]])
            logits, _ = manual(batch, weights, cfg)
            logp = logits.double().log_softmax(-1)
            check = reference(batch, use_cache=False).logits.log_softmax(-1)
            data = []
            for i, path in enumerate(paths):
                lp = [float(logp[i, len(prefix)-1+j, t]) for j,t in enumerate(path+[eos])]
                alt = [float(check[i, len(prefix)-1+j, t]) for j,t in enumerate(path+[eos])]
                assert max(abs(a-b) for a,b in zip(lp, alt)) < .001
                data.append(dict(ids=path, ln_steps=lp, reference_ln_steps=alt))
            rows.append(dict(prompt=prompt, prefix=prefix, suffix=suffix,
                             joined=tok.encode(prompt+suffix).ids, routes=data))
    for key in ("ln_steps", "reference_ln_steps"):
        scores = {r["suffix"]: [math.exp(sum(p[key])) for p in r["routes"]]
                  for r in rows if r["prompt"] == "The code is:"}
        assert scores["BC"][0] < scores["ID"][0]
        assert sum(scores["BC"]) > sum(scores["ID"])
    return dict(eos=eos, rows=rows)


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if path.exists():
        raise SystemExit("Choose a fresh output file")
    path.write_text(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False)+"\n")
