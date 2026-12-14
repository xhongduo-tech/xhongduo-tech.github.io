#!/usr/bin/env python3
"""验证书稿、论文笔记和项目里的代码：每个 ```python 块都会被真正运行，
其后紧跟的 ```output 块必须与实际输出逐字一致。

    python tools/verify_notes.py                 # 校验全部（需要 numpy；输出不一致则退出码 1）
    python tools/verify_notes.py --write         # 用真实输出覆盖 ```output 块（首次撰写时用）
    python tools/verify_notes.py content/book/1-1/1.md

这是「写作标准」的硬性一条：文章里展示的输出，必须是真的跑出来的。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"^(?P<ind>[ ]*)```(?P<lang>[\w+-]*)[ ]*\n(?P<body>.*?)^(?P=ind)```[ ]*$", re.M | re.S)


def run(code: str) -> str:
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return r.stdout.rstrip("\n")


def process(path: Path, write: bool) -> int:
    text = path.read_text(encoding="utf-8")
    if not re.match(r"---\n(?:.*\n)*?ran:", text):
        print(f"- {path.relative_to(ROOT)}：front matter 没有 ran:（尚未按新标准验证），跳过")
        return 0
    blocks = list(BLOCK.finditer(text))
    bad, ran, edits = 0, 0, []
    for i, b in enumerate(blocks):
        if b["lang"] != "python":
            continue
        code = textwrap.dedent(b["body"])
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        has_out = nxt and nxt["lang"] == "output" and not text[b.end():nxt.start()].strip()
        try:
            actual = run(code)
        except Exception as e:  # noqa: BLE001
            print(f"✗ {path.name}:{text[:b.start()].count(chr(10)) + 2} 运行失败\n{e}")
            bad += 1
            continue
        ran += 1
        if has_out:
            expected = textwrap.dedent(nxt["body"]).rstrip("\n")
            if expected != actual:
                if write:
                    ind = nxt["ind"]
                    new = "".join(f"{ind}{ln}\n" if ln else "\n" for ln in actual.split("\n"))
                    edits.append((nxt.start("body"), nxt.end("body"), new))
                else:
                    print(f"✗ {path.name}:{text[:nxt.start()].count(chr(10)) + 2} 输出不一致\n--- 文章里写的\n{expected}\n--- 实际输出\n{actual}")
                    bad += 1
        elif not write:
            print(f"· {path.name}:{text[:b.start()].count(chr(10)) + 2} 代码块没有 ```output（仅检查可运行）")
    for s, e, new in sorted(edits, reverse=True):
        text = text[:s] + new + text[e:]
    if edits:
        path.write_text(text, encoding="utf-8")
        print(f"✎ {path.name}: 更新了 {len(edits)} 个 output 块")
    print(f"{'✓' if not bad else '✗'} {path.relative_to(ROOT)}：运行 {ran} 个代码块，{bad} 个问题")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    files = [Path(f).resolve() for f in a.files] or sorted(
        path for kind in ("book", "articles", "projects")
        for path in (ROOT / "content" / kind).rglob("*.md")
    )
    sys.exit(1 if sum(process(f, a.write) for f in files) else 0)


if __name__ == "__main__":
    main()
