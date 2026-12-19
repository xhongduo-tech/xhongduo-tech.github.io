"""复核 6.11 选中的模型仓库，不下载权重，不执行仓库内的代码。
在项目根目录运行 python3.12 tools/check_book_6_11.py recheck.json
需要可访问 huggingface.co 的网络和 curl。输出顺序与 6.11.3 两张表一致。
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISIONS = [
    ("deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6"),
    ("moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"),
    ("Qwen/Qwen3.8-2.4T-A95B", "4f885e51d6bbfee5866446d56d3f96f336c39723"),
    ("zai-org/GLM-5", "c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2"),
    ("MiniMaxAI/MiniMax-M3", "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"),
    ("XiaomiMiMo/MiMo-V2-Flash", "7bcd25152243a37043045e8196144c8b65e11494"),
    ("stepfun-ai/Step-3.5-Flash", "ab446a3de5e171ea341227e24bb1f090e1b771f7"),
    ("inclusionAI/Ling-3.0-flash", "fcc60a52b34c69c6271d0ac8a8cb0815020b6a43"),
    ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "2dc98e2afe4face0e4ce40972a915c45368bd34a"),
    ("mistralai/Mistral-Large-3-675B-Instruct-2512", "51330c9da67945183568346369a07be224e5e1b0"),
    ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    ("thinkingmachines/Inkling", "828496eeae4c243ff1a22f7f28ff83694f2f7bc9"),
    ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
]


def fetch(url):
    return json.loads(subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
        "--max-time", "45", "--retry", "2", url,
    ]))


def inspect(pair):
    model, revision = pair
    metadata = fetch(f"https://huggingface.co/api/models/{model}/revision/{revision}")
    if metadata["sha"] != revision:
        raise ValueError(f"Unexpected revision for {model}")
    files = [f["rfilename"] for f in metadata["siblings"]]
    name = "config.json" if "config.json" in files else "params.json"
    url = f"https://huggingface.co/{model}/raw/{revision}/{name}"
    config = fetch(url)
    text = config.get("text_config", config)
    position = "max_position_embeddings" if "max_position_embeddings" in text else "model_max_length"
    return dict(model=model, revision=revision, revision_time=metadata["lastModified"],
                card_url=f"https://huggingface.co/{model}/blob/{revision}/README.md",
                config_url=url, field=("text_config." if "text_config" in config else "")+position,
                config_length=text[position], layers=text.get("num_hidden_layers", text.get("n_layers")),
                license_tag=metadata.get("cardData", {}).get("license"),
                safetensors_files=sum(f.endswith(".safetensors") for f in files))


def main(out):
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(inspect, REVISIONS))
    for row in rows:
        print(row["model"], row["revision_time"][:10], row["config_length"], row["layers"],
              row["license_tag"], row["safetensors_files"])
    print("模型数", len(rows), "配置值至少一百万", sum(r["config_length"] >= 1_000_000 for r in rows))
    Path(out).write_text(json.dumps(rows, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3.12 tools/check_book_6_11.py recheck.json")
    main(sys.argv[1])
