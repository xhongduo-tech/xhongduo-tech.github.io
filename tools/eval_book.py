"""Chapter 12.4, Python 3.12. Run in a separate environment with lm_eval[hf]==0.4.13."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")

MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
ARC = "210d026faf9955653af8916fad021475a3f00453"
# repository, revision, config directory, split, expected rows
TASKS = {
    "openbookqa": ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", "main", "test", 500),
    "arc_easy": ("allenai/ai2_arc", ARC, "ARC-Easy", "test", 2376),
    "arc_challenge": ("allenai/ai2_arc", ARC, "ARC-Challenge", "test", 1172),
    "winogrande": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "winogrande_xl", "validation", 1267),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data", "validation", 10042),
}
FILES = {
    "lmedata/openbookqa_validation.parquet": "35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206",
    "SmolLM2-135M/config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "SmolLM2-135M/generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "SmolLM2-135M/merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "SmolLM2-135M/model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "SmolLM2-135M/special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "SmolLM2-135M/tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "SmolLM2-135M/tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "SmolLM2-135M/vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    "lmedata/arc_challenge.parquet": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "lmedata/arc_easy.parquet": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "lmedata/hellaswag.parquet": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    "lmedata/openbookqa.parquet": "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
    "lmedata/winogrande.parquet": "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
}


def materialize(folder, name, url, offline):
    import requests

    dest = folder / name
    if not dest.exists():
        if offline:
            raise FileNotFoundError(dest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(".part")
        with requests.get(url, stream=True, timeout=180) as response, tmp.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
                raise ValueError(f"unexpected download: {name}")
        tmp.replace(dest)
    else:
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
                raise ValueError(f"unexpected local file: {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"book-12-4")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int, help="first N questions per task, for smoke tests only")
    parser.add_argument("--validation", action="store_true",
                        help="use SmolLM2's validation split for OpenBookQA only")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.validation:
        if args.tasks != ["openbookqa"]:
            parser.error("use --validation with --tasks openbookqa")
        repo, revision, config, _, size = TASKS["openbookqa"]
        TASKS["openbookqa"] = (repo, revision, config, "validation", size)
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if version("lm_eval") != "0.4.13":
        parser.error("requires lm_eval[hf]==0.4.13")

    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    folder = args.cache.resolve()
    for filename in FILES:
        if filename.startswith("SmolLM2-135M/"):
            url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{Path(filename).name}"
            materialize(folder, filename, url, args.offline)
    manager = TaskManager()
    configs = []
    for name in args.tasks:
        repo, revision, config, split, _ = TASKS[name]
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{config}/{split}-00000-of-00001.parquet"
        key = name + "_validation" if args.validation else name
        data = materialize(folder, f"lmedata/{key}.parquet", url, args.offline)
        # Keep the installed task's formatting, choice and metric functions.
        task = dict(load_yaml(manager.task_index[name].yaml_path, resolve_func=True))
        task.update(dataset_path="parquet", dataset_name=None,
                    dataset_kwargs={"data_files": {split: str(data)}},
                    training_split=None, test_split="test" if split == "test" else None,
                    validation_split="validation" if split == "validation" else None,
                    num_fewshot=0)
        configs.append(task)
    opts = dict(batch_size=8, device="cpu", num_fewshot=0, bootstrap_iters=0,
                apply_chat_template=False, random_seed=0, numpy_random_seed=0,
                torch_random_seed=0, fewshot_random_seed=0, limit=args.limit)
    result = simple_evaluate(model="hf", model_args={"pretrained": str(folder/"SmolLM2-135M"),
                             "dtype": args.dtype}, tasks=configs, task_manager=manager,
                             log_samples=True, **opts)
    packages = ("lm_eval", "torch", "transformers", "datasets", "numpy", "tokenizers", "accelerate")
    report = dict(model=MODEL, revision=REV, backend="hf", dtype=args.dtype,
                  versions={p: version(p) for p in packages}, python=platform.python_version(),
                  platform=platform.platform(), options=opts, scores={})
    for name in args.tasks:
        rows = sorted(result["samples"][name], key=lambda r: r["doc_id"])
        size = TASKS[name][-1]
        if [r["doc_id"] for r in rows] != list(range(min(args.limit or size, size))):
            raise ValueError(f"missing or duplicate rows in {name}")
        bits = {k: "".join(str(int(r[k])) for r in rows)
                for k in ("acc", "acc_norm") if k in rows[0]}
        counts = {k: v.count("1") for k, v in bits.items()}
        print(name, len(rows), counts, flush=True)
        report["scores"][name] = dict(dataset=TASKS[name], n=len(rows), counts=counts, correct_by_id=bits)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
