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
MATH_RE = re.compile(r"(\$\$.+?\$\$|(?<![\\$\w])\$(?![\s$])[^$\n]+?(?<![\s\\])\$(?![\w$]))", re.S)


def render_markdown(text: str) -> tuple[str, list[dict]]:
    """渲染 Markdown；保护 $...$ / $$...$$ 公式不被 Markdown 破坏，交给 KaTeX。"""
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
                    "footnotes", "admonition", "sane_lists", "def_list"],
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

    def load_note(self, slug: str):
        path = CONTENT / "notes" / f"{slug}.md"
        if not path.exists():
            return None
        meta, body = split_front_matter(path.read_text(encoding="utf-8"))
        html_body, toc = render_markdown(body)
        return {"html": html_body, "toc": toc, "meta": meta, "text": re.sub(r"\s+", " ", body)[:4000]}

    # ---- stats
    def stats(self) -> dict:
        total_min = sum(p.minutes for p in self.points)
        return {
            "parts": len(self.parts), "chapters": len(self.chapters),
            "sections": sum(len(c.sections) for c in self.chapters),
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

        # 首页
        self.page("index.html", "home.html", posts=self.posts[:5], path="/")

        # 书：目录 + 章节
        self.page("book/index.html", "book_index.html", title="目录", path="/book/")
        notes_count = 0
        for i, ch in enumerate(self.chapters):
            note = self.load_note(ch.slug)
            notes_count += bool(note)
            self.page(
                f"book/{ch.slug}/index.html", "chapter.html",
                title=f"{ch.id} {ch.title}", chapter=ch, note=note,
                prev=self.chapters[i - 1] if i else None,
                next=self.chapters[i + 1] if i + 1 < len(self.chapters) else None,
                path=f"/book/{ch.slug}/",
                days=sorted({p.day for p in ch.points}),
                related=[p for p in self.posts if ch.id in p["chapters"]],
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
        print(f"built → {DIST}  | {st} | posts={len(self.posts)} notes={notes_count}")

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
                              "pts": [p.id for p in c.points]} for c in pt.chapters],
            } for pt in self.parts],
            "days": [{
                "m": d.minutes,
                "pn": d.chapters[0].part.no,
                "items": [{
                    "c": it.chapter.id, "s": it.chapter.slug, "t": it.chapter.title,
                    "si": it.section.index, "st": it.section.title,
                    "p": [[p.id, p.text, p.minutes] for p in it.points],
                } for it in d.items],
                "labs": [[c.id, lab] for c, lab in d.labs],
            } for d in self.days],
        }

    def structure(self) -> dict:
        return {
            "chapters": {c.slug: [p.id for p in c.points] for c in self.chapters},
            "days": [[p.id for p in d.points] for d in self.days],
            "total": len(self.points),
        }

    def search_index(self) -> list[dict]:
        idx = []
        for c in self.chapters:
            idx.append({"t": f"{c.id} {c.title}", "u": self.url(f"/book/{c.slug}/"), "k": "章", "s": c.part.title})
            for s in c.sections:
                for p in s.points:
                    idx.append({"t": p.text, "u": self.url(f"/book/{c.slug}/#p-{p.id}"), "k": "点",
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
