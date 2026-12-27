"""在独立进程中复算精读稿的 Python 示例。只对可信稿件运行。

不传参时检查 content/papers 中的所有精读稿。可指定一个或多个 YAML 文件。
仅执行示例默认入口，不调用需额外数据集、模型或网络的可选函数。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

PAPERS = Path(__file__).resolve().parents[1] / "content" / "papers"


def verify(path: Path) -> bool:
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    code = metadata.get("implementation", "")
    if not code.strip():
        print(f"{path.name} 缺少实验代码")
        return False
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "example.py"
        script.write_text(code, encoding="utf-8")
        try:
            run = subprocess.run(
                [sys.executable, "-I", str(script)], cwd=folder, timeout=120,
                capture_output=True, text=True, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            print(f"{path.name} 执行超时")
            return False
        if run.returncode:
            print(f"{path.name} 未通过\n{run.stderr or run.stdout}")
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    paths = parser.parse_args().files or sorted(PAPERS.glob("*.yml"))
    if not paths:
        raise SystemExit("没有找到精读稿")
    failed = sum(not verify(path) for path in paths)
    print(f"复算 {len(paths)} 篇论文示例，{failed} 篇未通过")
    sys.exit(bool(failed))
