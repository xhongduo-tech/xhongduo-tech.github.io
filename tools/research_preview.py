#!/usr/bin/env python3
"""单独预览 Project 模块的专题研究页面（书模块被其他程序改动、整站构建跑不通时用）。

    python tools/research_preview.py [输出目录]      # 默认写到系统临时目录

做法：把构建产物写到指定目录，并在内存里给 site.yml 的分卷补上它没有覆盖到的大纲部分。
不改任何仓库文件，也不写 dist/。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build  # noqa: E402
import check_links as links  # noqa: E402
import research  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="research-preview-"))
    build.DIST = research.DIST = links.DIST = out

    original = build.Site.assign_volumes

    def assign_volumes(self) -> None:
        owner = {n: v for v in self.bk["volumes"] for n in v["parts"]}
        runs: list[list] = []
        for part in self.parts:
            vol = owner.get(part.no) or {"title": "（预览占位）", "parts": [], "goal": ""}
            if runs and runs[-1][0] is vol:
                runs[-1][1].append(part.no)
            else:
                runs.append([vol, [part.no]])
        volumes, seen = [], {}
        for vol, numbers in runs:
            if id(vol) in seen:
                seen[id(vol)]["parts"] += numbers
            else:
                item = {"title": vol["title"], "parts": list(numbers), "goal": vol.get("goal", "")}
                seen[id(vol)] = item
                volumes.append(item)
        self.bk["volumes"] = volumes
        original(self)

    build.Site.assign_volumes = assign_volumes

    site = build.Site()
    site.build()
    links.check_links()
    print(f"预览产物：{out}")


if __name__ == "__main__":
    main()
