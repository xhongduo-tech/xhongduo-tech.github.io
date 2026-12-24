#!/usr/bin/env python3
"""专题插图精确溢出体检：用浏览器实际渲染 SVG，用 getBBox() 量真实包围盒。

    python tools/check_fig_overflow.py [专题目录 ...]   # 默认 content/projects/topics 下全部专题

check_figs.py 用估算宽度（西文 0.58 em）判断越界，比实际渲染窄 5-8%，
所以「框内标签比框宽」「画布边缘被裁」这类问题它检不出来。这里改用
无头 Chrome 渲染后调 getBBox()，量到的就是真实像素。

两种溢出：
  canvas  文字包围盒超出 viewBox（会被 SVG 裁掉）
  box     居中标签（class 含 tc）比它所在的填充类圆角框还宽

依赖：本机装好的 Chrome 或 Chromium；找不到浏览器时直接报错退出。
"""
from __future__ import annotations

import html as H
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "content" / "projects" / "topics"
CSS_DIR = ROOT / "static" / "css"
CSS_FILES = ("main.css", "site.css", "research.css", "book.css")
FILL = {"c0", "ca", "cb", "cw", "cp"}

PROBE_JS = """<script>
window.addEventListener('load', () => {
  const out = [];
  const FILL = new Set(__FILL__);
  document.querySelectorAll('figure.fig').forEach(fig => {
    const name = fig.dataset.name;
    const svg = fig.querySelector('svg');
    if (!svg) return;
    const vb = svg.viewBox.baseVal, W = vb.width, H = vb.height;
    const rects = [...svg.querySelectorAll('rect')].map(r => ({
      x: +r.getAttribute('x'), y: +r.getAttribute('y'),
      w: +r.getAttribute('width'), h: +r.getAttribute('height'),
      cls: (r.getAttribute('class') || '').trim()
    })).filter(r => FILL.has(r.cls) && r.w > 30 && r.h > 14);
    svg.querySelectorAll('text').forEach(t => {
      const txt = t.textContent.trim();
      if (!txt) return;
      let bb; try { bb = t.getBBox(); } catch (e) { return; }
      const cls = (t.getAttribute('class') || '');
      const issues = [];
      if (bb.x < -0.5 || bb.y < -0.5 || bb.x + bb.width > W + 0.5 || bb.y + bb.height > H + 0.5)
        issues.push('canvas');
      if (cls.split(/\\s+/).includes('tc')) {
        const cx = bb.x + bb.width / 2, cy = bb.y + bb.height / 2;
        const host = rects.filter(r => cx >= r.x && cx <= r.x + r.w && cy >= r.y && cy <= r.y + r.h)
                          .sort((a, b) => (a.w * a.h) - (b.w * b.h))[0];
        if (host) {
          const over = Math.max(host.x - bb.x, (bb.x + bb.width) - (host.x + host.w));
          if (over > 1.0) issues.push('box+' + over.toFixed(1) + '/' + host.w);
        }
      }
      if (issues.length) out.push({ name, txt: txt.slice(0, 46), issues: issues.join(','),
                                    bb: [bb.x, bb.y, bb.width, bb.height].map(v => +v.toFixed(1)) });
    });
  });
  const pre = document.createElement('pre');
  pre.id = 'result';
  pre.textContent = JSON.stringify(out);
  document.body.appendChild(pre);
});
</script>
"""


def find_browser() -> str:
    for cand in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ):
        if Path(cand).exists():
            return cand
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        hit = shutil.which(name)
        if hit:
            return hit
    sys.exit("找不到 Chrome / Chromium，无法做精确溢出体检")


def build_page(svgs: list[tuple[str, Path]]) -> str:
    css = "\n".join((CSS_DIR / n).read_text(encoding="utf-8") for n in CSS_FILES)
    head = (
        '<!doctype html><html lang="zh-CN" data-theme="light"><meta charset=utf-8><style>'
        + css +
        "body{margin:0;padding:6px;background:#fff}.page{max-width:760px}"
        "figure.fig{margin:0 0 4px}</style>"
    )
    body = "".join(
        '<div class="page"><figure class="fig" data-name="' + name + '">'
        + p.read_text(encoding="utf-8") + "</figure></div>"
        for name, p in svgs
    )
    return head + body + PROBE_JS.replace("__FILL__", json.dumps(sorted(FILL)))


def main() -> int:
    dirs = [Path(a) for a in sys.argv[1:]] or sorted(p for p in TOPICS.iterdir() if p.is_dir())
    svgs: list[tuple[str, Path]] = []
    for d in dirs:
        for p in sorted((d / "figs").glob("*.svg")):
            svgs.append((d.name + "/" + p.stem, p))
    if not svgs:
        print("没有找到插图")
        return 1

    browser = find_browser()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "probe.html"
        page.write_text(build_page(svgs), encoding="utf-8")
        dom = subprocess.run(
            [browser, "--headless", "--disable-gpu", "--window-size=1280,900",
             "--virtual-time-budget=60000", "--dump-dom", "file://" + str(page)],
            capture_output=True, text=True, timeout=600,
        ).stdout
    m = re.search(r'<pre id="result">(.*?)</pre>', dom, re.S)
    if not m:
        print("浏览器没有返回测量结果（可能是 JS 没跑完）")
        return 2
    hits = json.loads(H.unescape(m.group(1)))

    box = [h for h in hits if "box" in h["issues"]]
    canvas = [h for h in hits if "canvas" in h["issues"]]
    print("检查 " + str(len(svgs)) + " 张图：框内溢出 " + str(len(box))
          + " 处，画布溢出 " + str(len(canvas)) + " 处")
    for h in hits:
        print("  " + h["issues"].ljust(16) + h["name"].ljust(44) + h["txt"])
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())