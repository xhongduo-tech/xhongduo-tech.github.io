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
from collections import Counter
import functools
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import pypdfium2 as pdfium
from playwright.sync_api import sync_playwright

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
        # Playwright 的 executable_path 不会像命令行那样在 PATH 中搜索。
        binary = shutil.which(c) if c else None
        if binary:
            return str(Path(binary).absolute())
    return None


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass


class BookServer(http.server.ThreadingHTTPServer):
    # 打印版同时取回八篇正文，还会请求字体与样式。
    request_queue_size = 64


def validate_pdf(path: Path, expected: set[str], figures: list[str]) -> None:
    headings = set()
    printed = Counter()
    with pdfium.PdfDocument(path) as book:
        for page in book:
            textpage = page.get_textpage()
            try:
                text = re.sub(r"\s+", "", textpage.get_text_bounded())
                headings.update(re.findall(r"第(\d+\.\d+\.\d+)节", text))
                printed.update(re.findall(r"图解\d+\.\d+\.\d+·\d{2}", text))
            finally:
                textpage.close()
                page.close()
        if expected - headings:
            raise RuntimeError(f"PDF 缺少小节 {sorted(expected - headings)}")
        wanted = Counter(figures)
        if wanted != printed or len(wanted) != len(figures):
            raise RuntimeError(f"图号不符，缺 {wanted-printed}，多 {printed-wanted}，"
                               f"网页重复 {[key for key, n in wanted.items() if n > 1]}")
        print(f"PDF 已核对 {len(book)} 页，{len(expected)} 节，{len(wanted)} 组知识点图练")


def render(chrome, url, output, budget, written):
    index = json.loads((DIST / "reader.json").read_text(encoding="utf-8"))
    sections = [u for u in index["units"] if u["k"] == "s" and (not written or u.get("w"))]
    expected = {u["t"].split()[0] for u in sections}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, args=["--disable-gpu"])
        try:
            page = browser.new_page()
            page.set_default_timeout(budget)
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector('body[data-pdf-ready="1"]', state="attached")
            status = page.locator("#pdf-status").inner_text()
            if "加载失败" in status or page.locator(".katex-error").count():
                raise RuntimeError(f"公式没有正确加载。{status}")
            if page.locator("#pdf-units .pdf-unit.k-s").count() != len(sections):
                raise RuntimeError("打印视图与目录不一致")
            figures = page.locator(".study-figure figcaption b").evaluate_all(
                r"labels => labels.map(b => b.textContent.replace(/\s/g, ''))")
            if (page.locator(".study-task[open] .study-answer").count() != 3 * len(figures)
                    or page.locator(".point-study").count() != len(figures)):
                raise RuntimeError("图号、练习和展开的答案数量不匹配")
            page.emulate_media(media="print")
            page.evaluate("async () => { await document.fonts.ready }")
            if page.evaluate("[...document.fonts].some(f => f.status === 'error')"):
                raise RuntimeError("打印字体加载失败")
            bad_labels = page.locator(".study-plot svg").evaluate_all("""plots => {
              const failed = [];
              for (const svg of plots) {
                const v = svg.viewBox.baseVal;
                const boxes = [...svg.querySelectorAll('text')].map(n => n.getBBox());
                if (boxes.some((r, i) => r.x < v.x || r.y < v.y ||
                    r.x+r.width > v.x+v.width || r.y+r.height > v.y+v.height ||
                    boxes.slice(i+1).some(b => b.x < r.x+r.width && r.x < b.x+b.width &&
                                                b.y < r.y+r.height && r.y < b.y+b.height))) {
                  failed.push(svg.closest('figure').querySelector('figcaption b').textContent);
                }
              }
              return failed;
            }""")
            if bad_labels:
                raise RuntimeError(f"图解文字越界或相互重叠 {bad_labels[:12]}")
            page.pdf(path=str(output), format="A4", print_background=True, prefer_css_page_size=True)
        finally:
            browser.close()
    validate_pdf(output, expected, figures)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DIST / "llm-book.pdf"))
    ap.add_argument("--written", action="store_true", help="只含已写成正文的章节")
    ap.add_argument("--budget", type=int, default=720000, help="页面就绪超时（毫秒），页面多时调大")
    args = ap.parse_args()

    if not (DIST / "book" / "pdf" / "index.html").exists():
        print("先运行 python tools/build.py", file=sys.stderr)
        return 2
    chrome = find_chrome()
    if not chrome:
        print("没找到 Chrome / Chromium（可用环境变量 CHROME 指定路径）", file=sys.stderr)
        return 2

    handler = functools.partial(Quiet, directory=str(DIST))
    with BookServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{port}/book/pdf/?all=1" + ("&w=1" if args.written else "")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"正在使用 {chrome} 导出 {url}", flush=True)
        try:
            # 写入临时目录，核对全部节号后再替换，避免把半成品发布到站点。
            with tempfile.TemporaryDirectory(dir=out.parent) as folder:
                tmp = Path(folder) / "book.pdf"
                render(chrome, url, tmp, args.budget, args.written)
                tmp.replace(out)
        finally:
            httpd.shutdown()
    print(f"✓ {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
