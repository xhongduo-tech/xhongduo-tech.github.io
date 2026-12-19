"""命令行只负责读写与报告错误。"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import top_words


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统计按空白分隔的词")
    parser.add_argument("path", type=Path, help="UTF-8 纯文本")
    parser.add_argument("-k", type=int, default=os.environ.get("BOOK_K", "3"))
    parser.add_argument("--log", action="store_true", help="将运行摘要写到标准错误")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("k 必须为正整数")
    try:
        with args.path.open(encoding="utf-8") as stream:
            rows = top_words(stream, k=args.k)
    except (OSError, UnicodeError) as exc:
        parser.error(f"无法读取 {args.path}，{exc}")
    print(json.dumps(rows, ensure_ascii=False))
    if args.log:
        print(json.dumps({"event": "counted", "rows": len(rows)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
