"""Compare padded and unpadded last-token states with local SmolLM2-135M-Instruct."""
import argparse
from hashlib import sha256
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer, AutoModel


@torch.inference_mode()
def run(folder):
    assert sha256((folder/"model.safetensors").read_bytes()).hexdigest() == (
        "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c")
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True,
                                      dtype=torch.float32, attn_implementation="eager").eval()
    sentences = ["Book", "Return the book today."]
    refs = []
    for sentence in sentences:
        single = tok(sentence, return_tensors="pt")
        refs.append(model(**single, use_cache=False).last_hidden_state[0, -1])
    print(torch.__version__, transformers.__version__)
    for side in ("right", "left"):
        tok.padding_side = side
        batch = tok(sentences, padding=True, return_tensors="pt")
        mask = batch.attention_mask
        assert mask.any(dim=1).all()
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        h = model(**batch, position_ids=positions, use_cache=False).last_hidden_state
        columns = torch.arange(mask.shape[1]).expand_as(mask)
        end = columns.masked_fill(mask == 0, -1).amax(1)
        print(side, batch.input_ids.tolist(), mask.tolist(), tuple(h.shape))
        for i, ref in enumerate(refs):
            torch.testing.assert_close(h[i, end[i]], ref, atol=1e-4, rtol=1e-4)
            error = (h[i, end[i]] - ref).abs()
            j = error.argmax()
            print("worst component", int(j), "reference", float(ref[j]),
                  "limit", float(1e-4 + ref[j].abs()*1e-4))
            by_count = mask[i].sum() - 1
            print(i, "column", int(end[i]), "error", float((h[i, end[i]]-ref).abs().max()),
                  "last column", float((h[i, -1]-ref).abs().max()),
                  "count minus one", float((h[i, by_count]-ref).abs().max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
