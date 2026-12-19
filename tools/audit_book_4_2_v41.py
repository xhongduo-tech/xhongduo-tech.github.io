"""Chapters 4.2.3, 5.6.1 and 5.10.5. No model code, templates or weights loaded.

Python 3.12 with tokenizers 0.23.3. Pass a local data directory containing
the three JSON files from the revision below. Run without arguments for URLs.
"""
import hashlib
import json
from pathlib import Path
import sys

REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/{REV}/"
DIGEST = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
}


def measure(path):
    from tokenizers import Tokenizer

    for name, digest in DIGEST.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from {REV}")
    model = json.loads((path / "config.json").read_bytes())
    settings = json.loads((path / "tokenizer_config.json").read_bytes())
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    c = model["text_config"]

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    # Only this hard-coded, plain-text chat example. A real service must use
    # the release's official boundary-aware encoding for arbitrary content.
    short = "<｜begin▁of▁sentence｜><｜User｜>点积<｜Assistant｜></think>"
    control = ["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"]
    tagged = [tok.token_to_id(x) for x in control]
    assert ids(short) == tagged[:2] + ids("点积") + tagged[2:]
    for text in ("点积", short, "书", "店", "书店"):
        print(text, ids(text))
    assert tok.decode(ids("书") + ids("店")) == tok.decode(ids("书店")) == "书店"
    print("pad model / tokenizer / eos", model["pad_token_id"],
          tok.token_to_id(settings["pad_token"]["content"]), model["eos_token_id"])
    basic = tok.get_vocab_size(with_added_tokens=False)
    total = tok.get_vocab_size(with_added_tokens=True)
    assert total == c["vocab_size"]
    print("base / added / total / width", basic, total-basic, total, c["hidden_size"])
    print("one dense table", total * c["hidden_size"], "tied", c["tie_word_embeddings"])

    # Budget for three logical arrays, at a hypothetical 2 bytes/element.
    # This excludes auxiliary heads, compressor state, flags, routing scratch,
    # alignment/paging, replicas and any low-precision packing.
    layers = c["num_hidden_layers"]
    ratios = c["compress_ratios"]
    sources = c["kv_source_layer_ids"]
    assert len(ratios) == layers + c["num_nextn_predict_layers"]
    print("nonlocal readers", sum(r > 0 for r in ratios[:layers]))
    print("sources", [(n, ratios[n]) for n in sources])
    for length in (131072, 1048576):
        assert length <= c["max_position_embeddings"]
        history = sum(length // ratios[n] for n in sources)
        window = min(length, c["sliding_window"]) * layers
        slots = (window * c["head_dim"], history * c["head_dim"],
                 history * c["index_head_dim"])
        mib = [n * 2 / 2**20 for n in slots]
        print("length / rows / window, latent, index MiB / subtotal", length, history, mib, sum(mib))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in DIGEST:
            print(URL + name)
    else:
        measure(Path(sys.argv[1]))
