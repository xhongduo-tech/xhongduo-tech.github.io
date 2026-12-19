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
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(folder, local_files_only=True,
                                      dtype=torch.float32, attn_implementation="eager").eval()
    sentences = ["Book", "Return the book today."]
    batch = tok(sentences, padding=True, return_tensors="pt")
    h = model(**batch, use_cache=False).last_hidden_state
    end = batch.attention_mask.sum(1)-1
    print(torch.__version__, transformers.__version__)
    print(batch.input_ids.tolist(), batch.attention_mask.tolist(), tuple(h.shape))
    for i, sentence in enumerate(sentences):
        single = tok(sentence, return_tensors="pt")
        ref = model(**single, use_cache=False).last_hidden_state[0, -1]
        torch.testing.assert_close(h[i, end[i]], ref, atol=1e-4, rtol=1e-4)
        print(i, int(end[i]), float((h[i, -1]-ref).abs().max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
