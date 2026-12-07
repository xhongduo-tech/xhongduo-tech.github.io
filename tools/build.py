#!/usr/bin/env python3
"""静态站点生成器：content/ + templates/ + static/  ->  dist/

用法：
    python tools/build.py            # 构建到 dist/
    python tools/build.py --check    # 只校验大纲并打印统计
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import re
import shutil
import sys
from email.utils import format_datetime
from pathlib import Path

import markdown
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pygments.formatters import HtmlFormatter

sys.path.insert(0, str(Path(__file__).parent))
from curriculum import load_parts, schedule  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
DIST = ROOT / "dist"


# ───────────────────────── markdown ─────────────────────────

CODE_RE = re.compile(r"(^```.*?^```|^~~~.*?^~~~|`[^`\n]+`)", re.S | re.M)
MATH_RE = re.compile(r"(\$\$.+?\$\$|(?<![\\$A-Za-z0-9_])\$(?![\s$])[^$\n]+?(?<![\s\\])\$(?![A-Za-z0-9_$]))", re.S)  # 汉字紧贴 $ 也算公式


FIG_RE = re.compile(r"^\{\{(fig|widget):([\w-]+)\s*\|\s*(.+?)\}\}\s*$", re.M)


def render_markdown(text: str, figdir: Path | None = None) -> tuple[str, list[dict]]:
    """渲染 Markdown；保护 $...$ / $$...$$ 公式不被 Markdown 破坏，交给 KaTeX。

    额外语法（正文用）：
      {{fig:名字|图注}}      把 figdir/名字.svg 内联为 <figure class="fig">（颜色走 CSS 变量，明暗主题自动适配；SVG 带 data-anim 则进入视口时播放动画）
      {{widget:名字|图注}}   交互组件，由 static/js/widgets.js 里同名的组件渲染
      <details class="deep" markdown="1"> …… </details>   折叠的「深入」块（md_in_html）
    """
    figs: list[tuple[str, str, str]] = []

    def take_fig(m: re.Match) -> str:
        figs.append((m.group(1), m.group(2), m.group(3)))
        return f"\nXFIGPH{len(figs) - 1}XFIGPH\n"

    text = FIG_RE.sub(take_fig, text)
    stash: list[str] = []

    def hide(m: re.Match) -> str:
        stash.append(m.group(0))
        return f"XMATHPH{len(stash) - 1}XMATHPH"

    parts = CODE_RE.split(text)
    for i in range(0, len(parts), 2):  # 偶数位是非代码文本
        parts[i] = MATH_RE.sub(hide, parts[i])
    protected = "".join(parts)

    md = markdown.Markdown(
        extensions=["fenced_code", "codehilite", "tables", "toc", "attr_list",
                    "footnotes", "admonition", "sane_lists", "def_list", "md_in_html"],
        extension_configs={
            "codehilite": {"css_class": "codehilite", "guess_lang": False},
            "toc": {"permalink": "#", "toc_depth": "2-3"},
        },
        output_format="html5",
    )
    out = md.convert(protected)

    def restore(m: re.Match) -> str:
        raw = html.escape(stash[int(m.group(1))], quote=False)
        cls = "math-display" if raw.startswith("$$") else "math-inline"
        return f'<span class="{cls}">{raw}</span>'

    def fig_html(m: re.Match) -> str:
        kind, name, cap = figs[int(m.group(1))]
        n = int(m.group(1)) + 1
        cap_html = f'<figcaption><b>图 {n}</b>　{html.escape(cap)}</figcaption>'
        if kind == "widget":
            return (f'<figure class="fig widget" id="fig-{n}" data-widget="{name}"><div class="w-mount">'
                    f'<noscript>这是一个交互组件，需要启用 JavaScript。</noscript></div>{cap_html}</figure>')
        f = (figdir / f"{name}.svg") if figdir else None
        if not f or not f.exists():
            raise FileNotFoundError(f"找不到插图 {name}.svg（目录 {figdir}）")
        svg = f.read_text(encoding="utf-8").strip()
        anim = ' data-anim="1"' if "data-anim" in svg else ""
        return f'<figure class="fig" id="fig-{n}"{anim}>{svg}{cap_html}</figure>'

    

    out = re.sub(r"<p>XFIGPH(\d+)XFIGPH</p>", fig_html, out)
    out = re.sub(r"XMATHPH(\d+)XMATHPH", restore, out)
    return out, md.toc_tokens


def split_front_matter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        return yaml.safe_load(fm) or {}, body.lstrip("\n")
    return {}, text


def count_words(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) + len(re.findall(r"[A-Za-z0-9_]+", text))


ROMAN = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def roman(n: int) -> str:
    if n == 0:
        return "序"
    out = ""
    for v, r in ROMAN:
        while n >= v:
            out += r
            n -= v
    return out


LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def parse_sources(raw: str) -> list[dict]:
    """`> src:` 行 -> [{text, url?}]；条目以 ` · ` 分隔，可写成 Markdown 链接。"""
    items = []
    for part in [x.strip() for x in raw.split(" · ") if x.strip()]:
        m = LINK_RE.fullmatch(part)
        items.append({"text": m.group(1), "url": m.group(2)} if m else {"text": part, "url": None})
    return items


FENCE_LANG_RE = re.compile(r"^```[ \t]*([\w+#.-]*)", re.M)


def annotate_code(body_md: str, html_out: str) -> str:
    """给 codehilite 代码块加 data-lang（按出现顺序与 Markdown 围栏对应）。"""
    langs, inside = [], False
    for m in re.finditer(r"^```[ \t]*([\w+#.-]*)[^\n]*$", body_md, re.M):
        if not inside:
            langs.append(m.group(1) or "text")
        inside = not inside
    it = iter(langs)
    return re.sub(r'<div class="codehilite">', lambda _: f'<div class="codehilite" data-lang="{next(it, "text")}">', html_out)


def reading_minutes(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, round(cjk / 350 + words / 220))


# ───────────────────────── build ─────────────────────────

REDIRECT = """<!doctype html><meta charset="utf-8"><title>moved</title>
<meta http-equiv="refresh" content="0; url={base}/about/#checkin">
<script>location.replace("{base}/about/" + (location.hash.replace(/^#d(\\d+)$/, "#day-$1") || "#checkin"))</script>
<p>学习计划已并入 <a href="{base}/about/#checkin">About 的每日打卡</a>。</p>
"""

class Site:
    def __init__(self, check_only: bool = False):
        self.cfg = yaml.safe_load((ROOT / "site.yml").read_text(encoding="utf-8"))
        self.base = self.cfg.get("base_path", "").rstrip("/")
        self.bk = self.cfg["book"]
        self.parts = load_parts(CONTENT / "curriculum")
        self.chapters = [c for p in self.parts for c in p.chapters]
        self.points = [pt for c in self.chapters for pt in c.points]
        self.days = schedule(self.parts, self.bk["study_minutes"])
        self.assign_pages()
        self.weeks = max(1, (len(self.days) + 4) // 5)
        self.check_only = check_only
        self.env = Environment(
            loader=FileSystemLoader(ROOT / "templates"),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True, lstrip_blocks=True,
        )
        self.env.filters["hours"] = lambda m: f"{m / 60:.1f}"
        self.env.filters["roman"] = roman
        self.env.globals.update(
            site=self.cfg, base=self.base, book=self.bk, parts=self.parts,
            now=dt.datetime.now(dt.timezone.utc), build_year=dt.date.today().year,
        )
        self.posts = self.load_posts()
        self.sections = [s for c in self.chapters for s in c.sections]
        for sec in self.sections:
            sec.note = self.load_article(sec)

    # ---- helpers
    POINTS_PER_PAGE = 6  # 折合页码：每 6 个知识点约一页

    def assign_pages(self) -> None:
        n = 0
        for part in self.parts:
            part.pstart = n // self.POINTS_PER_PAGE + 1
            for ch in part.chapters:
                ch.pstart = n // self.POINTS_PER_PAGE + 1
                n += len(ch.points)
                ch.pend = max(ch.pstart, (n - 1) // self.POINTS_PER_PAGE + 1)
                ch.sources = parse_sources(ch.src) if ch.src else []
            part.pend = n and (n - 1) // self.POINTS_PER_PAGE + 1
        self.total_pages = (n - 1) // self.POINTS_PER_PAGE + 1

    def url(self, path: str) -> str:
        return f"{self.base}{path}"

    def write(self, rel: str, content: str) -> None:
        target = DIST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def page(self, rel: str, template: str, **ctx) -> None:
        ctx.setdefault("path", "/" + rel.replace("index.html", ""))
        ctx.setdefault("title", None)
        self.write(rel, self.env.get_template(template).render(**ctx))

    # ---- content loaders
    def load_posts(self) -> list[dict]:
        posts = []
        for path in sorted((CONTENT / "posts").glob("*.md")):
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            if meta.get("draft"):
                continue
            slug = meta.get("slug") or re.sub(r"^\d{4}-\d{2}-\d{2}-", "", path.stem)
            date = meta.get("date")
            if isinstance(date, str):
                date = dt.date.fromisoformat(date)
            html_body, toc = render_markdown(body)
            html_body = annotate_code(body, html_body)
            posts.append({
                "slug": slug, "title": meta["title"], "date": date,
                "chapters": [str(c) for c in meta.get("chapters", [])],
                "sha": hashlib.sha1(f"{slug}|{date}".encode()).hexdigest()[:7],
                "words": count_words(body), "kb": round(len(body.encode()) / 1024, 1),
                "tags": meta.get("tags", []), "summary": meta.get("summary", ""),
                "math": bool(meta.get("math")), "mermaid": bool(meta.get("mermaid")),
                "html": html_body, "toc": toc, "minutes": reading_minutes(body),
                "text": re.sub(r"\s+", " ", body)[:4000],
            })
        posts.sort(key=lambda p: p["date"], reverse=True)
        return posts

    DONE_BOX = ('<label class="done-box" title="学完这一点后打勾，进度会同步到打卡面板">'
                '<input type="checkbox" data-pid="{pid}"><span>学完</span></label>')

    def load_article(self, sec) -> dict | None:
        """content/book/<章 slug>/<小节序号>.md → 这一节的正文。每个知识点对应一个 `## NN 标题 {#nNN}`。
        这就是全书唯一的一套内容：目录、章节页、打卡面板都链接到这里。"""
        ch = sec.chapter
        path = CONTENT / "book" / ch.slug / f"{sec.index}.md"
        if not path.exists():
            return None
        meta, body = split_front_matter(path.read_text(encoding="utf-8"))
        if meta.get("draft"):
            return None
        html_body, toc = render_markdown(body, figdir=path.parent / "figs")
        html_body = annotate_code(body, html_body)
        marks = [t for t in toc if re.fullmatch(r"n\d\d", t["id"])]
        if len(marks) != len(sec.points):
            print(f"  ⚠ {sec.label} 正文有 {len(marks)} 个知识点标题 (## NN … {{#nNN}})，大纲里有 {len(sec.points)} 个", file=sys.stderr)

        def add_box(m: re.Match) -> str:  # 每个知识点标题右侧加一个「学完」打勾框
            i = int(m.group(2)) - 1
            if i >= len(sec.points):
                return m.group(0)
            return f'{m.group(1)}{self.DONE_BOX.format(pid=sec.points[i].id)}</h2>'

        html_body = re.sub(r'(<h2 id="n(\d\d)">.*?)</h2>', add_box, html_body, flags=re.S)
        return {"html": html_body, "toc": toc, "meta": meta, "words": count_words(body),
                "minutes": max(reading_minutes(body), 1), "text": re.sub(r"\s+", " ", body)[:4000]}

    def sec_url(self, sec) -> str:
        """已撰写 → 小节页；未撰写 → 章节页里该小节的位置。"""
        return self.url(f"/book/{sec.slug}/" if sec.note else f"/book/{sec.chapter.slug}/#s-{sec.index}")

    def written_ids(self, ch=None) -> list[str]:
        """已经有正文的知识点 id。"""
        return [p.id for c in ([ch] if ch else self.chapters) for s in c.sections if s.note for p in s.points]

    # ---- stats
    def stats(self) -> dict:
        total_min = sum(p.minutes for p in self.points)
        return {
            "parts": len(self.parts), "chapters": len(self.chapters),
            "sections": len(self.sections), "written": sum(1 for s in self.sections if s.note),
            "points": len(self.points), "hours": round(total_min / 60),
            "days": len(self.days), "weeks": self.weeks,
        }

    # ---- build steps
    def build(self) -> None:
        DIST.mkdir(parents=True, exist_ok=True)
        for child in DIST.iterdir():  # 清空内容但保留目录本身（本地预览服务器的 cwd 不会失效）
            shutil.rmtree(child) if child.is_dir() else child.unlink()
        shutil.copytree(ROOT / "static", DIST / "static")
        self.write("static/css/syntax.css", self.syntax_css())

        st = self.stats()
        self.env.globals["stats"] = st
        self.env.globals["total_pages"] = self.total_pages
        self.env.globals["sec_url"] = self.sec_url

        # 首页
        self.page("index.html", "home.html", posts=self.posts[:5], path="/")

        # 书：目录 + 章节
        self.page("book/index.html", "book_index.html", title="目录", path="/book/")
        for i, ch in enumerate(self.chapters):
            self.page(
                f"book/{ch.slug}/index.html", "chapter.html",
                title=f"{ch.id} {ch.title}", chapter=ch,
                prev=self.chapters[i - 1] if i else None,
                next=self.chapters[i + 1] if i + 1 < len(self.chapters) else None,
                path=f"/book/{ch.slug}/",
                days=sorted({p.day for p in ch.points}),
                related=[p for p in self.posts if ch.id in p["chapters"]],
            )

        # 小节正文页
        for i, sec in enumerate(self.sections):
            if not sec.note:
                continue
            ch = sec.chapter
            self.page(
                f"book/{sec.slug}/index.html", "section.html",
                title=f"{sec.label} {sec.title}", chapter=ch, sec=sec, note=sec.note,
                prev_s=self.sections[i - 1] if i else None,
                next_s=self.sections[i + 1] if i + 1 < len(self.sections) else None,
                path=f"/book/{sec.slug}/",
                day=sec.points[0].day if sec.points else 0,
            )

        # 旧的 /plan/ 已并入 About 的打卡面板：保留一个跳转页，避免旧链接 404
        self.write("plan/index.html", REDIRECT.format(base=self.base))

        # 博客
        self.page("posts/index.html", "posts.html", title="文章", all_posts=self.posts, path="/posts/")
        for i, p in enumerate(self.posts):
            self.page(
                f"posts/{p['slug']}/index.html", "post.html", title=p["title"], post=p,
                prev=self.posts[i + 1] if i + 1 < len(self.posts) else None,
                next=self.posts[i - 1] if i else None,
                path=f"/posts/{p['slug']}/",
                related=[c for c in self.chapters if c.id in p["chapters"]],
            )

        # 独立页面
        for path in (CONTENT / "pages").glob("*.md"):
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            layout = meta.get("layout", "page")
            intro_md, _, outro_md = body.partition("<!--checkin-->")
            body_html, toc = render_markdown(intro_md)
            outro_html, _ = render_markdown(outro_md) if outro_md.strip() else ("", [])
            self.page(f"{path.stem}/index.html", f"{layout}.html", title=meta["title"],
                      body=body_html, outro=outro_html, toc=toc, path=f"/{path.stem}/")
        self.page("404.html", "404.html", title="404", path="/404.html")

        # 机器可读产物
        self.write("search.json", json.dumps(self.search_index(), ensure_ascii=False, separators=(",", ":")))
        self.write("plan.json", json.dumps(self.plan(), ensure_ascii=False, separators=(",", ":")))
        self.write("structure.json", json.dumps(self.structure(), separators=(",", ":")))
        self.write("feed.xml", self.feed())
        self.write("sitemap.xml", self.sitemap())
        self.write("robots.txt", f"User-agent: *\nAllow: /\nSitemap: {self.cfg['url']}/sitemap.xml\n")
        self.write(".nojekyll", "")
        print(f"built → {DIST}  | {st} | posts={len(self.posts)} written={st['written']}/{st['sections']} sections")

    def syntax_css(self) -> str:
        light = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
        dark = HtmlFormatter(style="github-dark").get_style_defs('[data-theme="dark"] .codehilite')
        return f"/* generated */\n{light}\n{dark}\n"

    def plan(self) -> dict:
        """About 页打卡面板的数据：目录结构 + 每天要完成的知识点（与大纲逐点对应）。"""
        weeks = [self.days[i:i + 5] for i in range(0, len(self.days), 5)]
        wk_titles = []
        for wk in weeks:
            cids = list(dict.fromkeys(c.id for d in wk for c in d.chapters))
            wk_titles.append(f"{wk[0].chapters[0].part.title} · " + (cids[0] if len(cids) == 1 else f"{cids[0]}–{cids[-1]}"))
        return {
            "total": len(self.points), "version": self.bk.get("edition", ""),
            "weeks": wk_titles,
            "parts": [{
                "no": pt.no, "title": pt.title,
                "chapters": [{"id": c.id, "slug": c.slug, "title": c.title, "new": bool(c.verified),
                              "w": self.written_ids(c), "pts": [p.id for p in c.points]} for c in pt.chapters],
            } for pt in self.parts],
            "days": [{
                "m": d.minutes,
                "pn": d.chapters[0].part.no,
                "items": [{
                    "c": it.chapter.id, "s": it.chapter.slug, "t": it.chapter.title,
                    "si": it.section.index, "st": it.section.title, "w": 1 if it.section.note else 0,
                    "p": [[p.id, p.text, p.minutes, it.section.points.index(p) + 1] for p in it.points],
                } for it in d.items],
                "labs": [[c.id, lab] for c, lab in d.labs],
            } for d in self.days],
        }

    def structure(self) -> dict:
        return {
            "chapters": {c.slug: [p.id for p in c.points] for c in self.chapters},
            "days": [[p.id for p in d.points] for d in self.days],
            "total": len(self.points),
            "written": self.written_ids(),
        }

    def search_index(self) -> list[dict]:
        idx = []
        for c in self.chapters:
            idx.append({"t": f"{c.id} {c.title}", "u": self.url(f"/book/{c.slug}/"), "k": "章", "s": c.part.title})
            for s in c.sections:
                if s.note:
                    idx.append({"t": f"{s.label} {s.title}", "u": self.url(f"/book/{s.slug}/"), "k": "节",
                                "s": f"{c.id} {c.title}", "x": s.note["text"][:160]})
                for p in s.points:
                    n = s.points.index(p) + 1
                    u = f"/book/{s.slug}/#n{n:02d}" if s.note else f"/book/{c.slug}/#p-{p.id}"
                    idx.append({"t": p.text, "u": self.url(u), "k": "点",
                                "s": f"{c.id} {c.title} › {s.title}"})
        for p in self.posts:
            idx.append({"t": p["title"], "u": self.url(f"/posts/{p['slug']}/"), "k": "文",
                        "s": " ".join(p["tags"]), "x": p["summary"]})
        return idx

    def feed(self) -> str:
        items = []
        for p in self.posts[:20]:
            link = f"{self.cfg['url']}/posts/{p['slug']}/"
            pub = format_datetime(dt.datetime.combine(p["date"], dt.time(), tzinfo=dt.timezone.utc))
            items.append(
                f"<item><title>{html.escape(p['title'])}</title><link>{link}</link><guid>{link}</guid>"
                f"<pubDate>{pub}</pubDate><description>{html.escape(p['summary'])}</description></item>"
            )
        return (
            '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
            f"<title>{html.escape(self.cfg['title'])}</title><link>{self.cfg['url']}</link>"
            f"<description>{html.escape(self.cfg['description'])}</description>"
            f"<language>{self.cfg['lang']}</language>{''.join(items)}</channel></rss>"
        )

    def sitemap(self) -> str:
        base = self.cfg["url"]
        urls = ["/", "/book/", "/posts/"]
        urls += [f"/book/{c.slug}/" for c in self.chapters]
        urls += [f"/book/{s.slug}/" for s in self.sections if s.note]
        urls += [f"/posts/{p['slug']}/" for p in self.posts]
        urls += [f"/{p.stem}/" for p in (CONTENT / "pages").glob("*.md")]
        body = "".join(f"<url><loc>{base}{u}</loc></url>" for u in urls)
        return f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验大纲并打印统计")
    args = ap.parse_args()
    site = Site(check_only=args.check)
    if args.check:
        print(json.dumps(site.stats(), ensure_ascii=False, indent=2))
        return
    site.build()


if __name__ == "__main__":
    main()
