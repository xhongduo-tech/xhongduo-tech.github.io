#!/usr/bin/env python3
"""把整本书渲染成 dist/llm-book.pdf（需要本机有 Chrome / Chromium；先跑 tools/build.py）。

做法：起一个本地静态服务器托管 dist/，让无头 Chrome 打开 /book/pdf/?all=1（那个页面会把全书拼成一份连续文档），
再用浏览器自带的「打印为 PDF」输出。公式靠 CDN 上的 KaTeX 渲染，所以需要联网。

    python tools/make_pdf.py                # 全书（含未写小节的大纲）
    python tools/make_pdf.py --written      # 只含已写成正文的章节
    python tools/make_pdf.py --out x.pdf    # 指定输出位置
部署时由 .github/workflows/deploy.yml 调用；失败不影响站点发布（站点上的「全书 PDF」会回退到浏览器打印页）。
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import shutil
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"

CANDIDATES = [
    os.environ.get("CHROME", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
]


def find_chrome() -> str | None:
    for c in CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    return None


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DIST / "llm-book.pdf"))
    ap.add_argument("--written", action="store_true", help="只含已写成正文的章节")
    ap.add_argument("--budget", type=int, default=240000, help="虚拟时间预算（毫秒），页面多时调大")
    args = ap.parse_args()

    if not (DIST / "book" / "pdf" / "index.html").exists():
        print("先运行 python tools/build.py", file=sys.stderr)
        return 2
    chrome = find_chrome()
    if not chrome:
        print("没找到 Chrome / Chromium（可用环境变量 CHROME 指定路径）", file=sys.stderr)
        return 2

    handler = functools.partial(Quiet, directory=str(DIST))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{port}/book/pdf/?all=1" + ("&w=1" if args.written else "")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--hide-scrollbars",
               f"--virtual-time-budget={args.budget}", f"--print-to-pdf={out}", url]
        if os.environ.get("CI") or os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        print("→", " ".join(cmd[:1] + cmd[1:3]), "…", url)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        httpd.shutdown()
    if not out.exists() or out.stat().st_size < 10_000:
        print(res.stdout[-1500:], file=sys.stderr)
        print("没有生成 PDF", file=sys.stderr)
        return 1
    print(f"✓ {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
