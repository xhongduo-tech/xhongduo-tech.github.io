#!/usr/bin/env python3
"""静态站点生成器：content/ + templates/ + static/  ->  dist/

用法：
    python tools/build.py            # 构建到 dist/
    python tools/build.py --check    # 只校验大纲并打印统计
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import html
import json
import re
import shutil
import sys
from email.utils import format_datetime
from html.parser import HTMLParser
from pathlib import Path

import markdown
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pygments.formatters import HtmlFormatter

sys.path.insert(0, str(Path(__file__).parent))
from study import annotate as add_studies
from close_reads import load_close_reads
from papers import ARXIV, EDITIONS, load_guides, source_index
from check_links import check_links  # noqa: E402
from curriculum import load_parts, schedule  # noqa: E402
from engineering import bind_book
from research import load_topics, build_research, organize_topics, search_rows  # noqa: E402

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
      <details class="deep" markdown="1"> …… </details>   默认展开的「深入」块（md_in_html）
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
            "footnotes": {"BACKLINK_TITLE": "返回正文第 %d 处脚注", "SEPARATOR": "-"},
            "toc": {"permalink": "#", "toc_depth": "2-3"},
        },
        output_format="html5",
    )
    out = md.convert(protected)
    if figdir is not None:
        # 正文中的推导和选读随文展示，练习答案仍由读者自行打开。
        out = re.sub(r'<details class="deep(?: [^"]*)?">', lambda m: m[0][:-1] + ' open>', out)

    def restore(m: re.Match) -> str:
        raw = html.escape(stash[int(m.group(1))], quote=False)
        cls = "math-display" if raw.startswith("$$") else "math-inline"
        math = f'<span class="{cls}">{raw}</span>'
        punctuation = m.group(2)
        # WebKit 允许在行内滚动盒之后换行，可能使紧跟公式的句读落到行首。
        if punctuation and cls == "math-inline":
            return f'<span class="math-run">{math}{punctuation}</span>'
        return math + punctuation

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

    out = re.sub(r"<table>.*?</table>", r'<div class="table-wrap">\g<0></div>', out, flags=re.S)
    out = re.sub(r"<p>XFIGPH(\d+)XFIGPH</p>", fig_html, out)
    out = re.sub(r"XMATHPH(\d+)XMATHPH([，。！？、：；）】」』]*)", restore, out)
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


def group_sources(chapter) -> list[dict]:
    """长书目按正文首次引用的小节归类，保留尚未内联引用的全章资料。"""
    if len(chapter.sources) <= 12:
        return []
    first = {}
    for section in chapter.sections:
        if section.note:
            for href in re.findall(r'<a\b[^>]*\bhref="([^"]+)"', section.note["html"]):
                first.setdefault(html.unescape(href), section.label)
    sources = {}
    for item in chapter.sources:
        sources.setdefault(first.get(item.get("url")), []).append(item)
    if len(sources) <= 1:
        return []
    groups = [dict(title=f"{s.label} {s.title}", entries=sources[s.label])
              for s in chapter.sections if s.label in sources]
    if None in sources:
        groups.append(dict(title="全章补充资料", entries=sources[None]))
    return groups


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


class MainText(HTMLParser):
    """Count visible prose, including open supplements but not answers or SVG labels."""

    def __init__(self):
        super().__init__()
        self.hidden = []
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag == "svg" or (tag == "details" and (self.hidden or "open" not in dict(attrs))):
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()

    def handle_data(self, data):
        if not self.hidden:
            self.chunks.append(data)


def reading_minutes(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, round(cjk / 350 + words / 220))


# ───────────────────────── build ─────────────────────────

REDIRECT = """<!doctype html><meta charset="utf-8"><title>moved</title>
<meta http-equiv="refresh" content="0; url={base}{to}">
<script>location.replace("{base}{path}"+location.search+location.hash)</script>
<p>此页面已移动到 <a href="{base}{to}">{to}</a>。</p>
"""


class Site:
    def __init__(self, check_only: bool = False, *, refresh_spots: bool = False):
        self.cfg = yaml.safe_load((ROOT / "site.yml").read_text(encoding="utf-8"))
        self.base = self.cfg.get("base_path", "").rstrip("/")
        self.bk = self.cfg["book"]
        self.nav = self.cfg["navigation"]
        self.parts = load_parts(CONTENT / "curriculum")
        self.chapters = [c for p in self.parts for c in p.chapters]
        self.points = [pt for c in self.chapters for pt in c.points]
        self.days = schedule(self.parts, self.bk["study_minutes"])
        self.assign_volumes()
        week = self.bk["days_per_week"]
        self.weeks = max(1, (len(self.days) + week - 1) // week)
        self.check_only = check_only
        self.env = Environment(
            loader=FileSystemLoader(ROOT / "templates"),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True, lstrip_blocks=True,
        )
        self.env.filters["hours"] = lambda m: f"{m / 60:.1f}"
        self.env.filters["roman"] = roman
        self.env.globals.update(
            site=self.cfg, base=self.base, book=self.bk, parts=self.parts, volumes=self.volumes,
            atlas_assets={
                name: f"{self.base}/static/{name}?v=" + hashlib.sha256((ROOT / "static" / name).read_bytes()).hexdigest()[:12]
                for name in ("js/atlas.js", "js/catalogue.js", "css/reading.css", "css/jackets.css", "js/papers.js", "css/atlas.css", "css/papers.css",
                             "js/paper-open.js", "js/reading-settings.js", "js/paper-bar.js",
                             "js/paper.js", "js/wordvec.js", "css/wordvec.css", "js/source.js", "js/paper-viewer.js")
            },
            now=dt.datetime.now(dt.timezone.utc), build_year=dt.date.today().year,
        )
        self.guides = load_guides(self.chapters)
        self.guides_by_id = {g["slug"]: g for g in self.guides}
        self.guides_by_id.update((g["source_id"], g) for g in self.guides if g["source_id"] != g["slug"])
        self.paper_sources = source_index(self.chapters, self.guides)
        for source in self.paper_sources:
            if source.get('guide'):
                guide = self.guides_by_id[source['id']]
                guide['priority'] = source['priority']
                if 'study' in source:
                    guide['study'] = source['study']
        self.guides_by_chapter = {ch.id: [] for ch in self.chapters}
        indexed = {item['id']: item for item in self.paper_sources}
        self.reviews = load_close_reads(self.paper_sources, refresh_spots=refresh_spots)
        self.library = self.guides + self.reviews
        self.reviews_by_slug = {g['slug']: g for g in self.reviews}
        for g in self.library:
            for cid in indexed[g['source_id']]['chapters']:
                self.guides_by_chapter[cid].append(g)
        self.main_path = yaml.safe_load((ROOT / "content/reading-main.yml").read_text(encoding="utf-8"))
        self.main_steps = {}
        previous = None
        if not self.main_path["stages"]:
            raise ValueError("阅读主线缺少阶段")
        for stage in self.main_path["stages"]:
            if not stage["steps"]:
                raise ValueError(f"阅读主线「{stage['label']}」缺少选文")
            for step in stage["steps"]:
                paper = self.guides_by_id[step["id"]]
                if paper["slug"] in self.main_steps or not step["why"].strip():
                    raise ValueError(f"主线论文重复或缺少导读 {paper['slug']}")
                step.update(paper=paper, number=len(self.main_steps) + 1)
                self.main_steps[paper["slug"]] = step
                if previous:
                    previous["next"] = paper
                previous = step
        self.paths = yaml.safe_load((ROOT / "content/reading-paths.yml").read_text(encoding="utf-8"))
        readings = {**self.reviews_by_slug, **self.guides_by_id}
        self.routes_by_paper = {}
        for number, path in enumerate(self.paths, 1):
            path['anchor'] = f"route-{number}"
            path['sequence'] = [(readings[key], why) for key, why in path['steps'].items()]
            for i, (paper, why) in enumerate(path['sequence']):
                self.routes_by_paper.setdefault(paper['slug'], []).append({
                    'route': path, 'position': i + 1, 'why': why,
                    'next': path['sequence'][i + 1] if i + 1 < len(path['sequence']) else None,
                })
        missing = {g['slug'] for g in self.guides} - self.routes_by_paper.keys()
        if missing:
            raise ValueError(f"精读稿尚未编入阅读路线 {sorted(missing)}")
        self.articles = self.load_essays("articles")
        self.env.globals["essay_slugs"] = " ".join(post["slug"] for post in self.articles)
        self.projects = self.load_essays("projects")
        self.projects.sort(key=lambda p: (p["lab"] or {}).get("order", 999))
        self.sections = [s for c in self.chapters for s in c.sections]
        self.by_label = {s.label: s for s in self.sections}
        for sec in self.sections:
            sec.note = self.load_section(sec)
        for chapter in self.chapters:
            chapter.source_groups = group_sources(chapter)
        questions = set()
        for route in self.paths:
            title = route["title"]
            exercise = route.get("practice") or {}
            for field in ("question", "answer", "boundary"):
                if not isinstance(exercise.get(field), str) or not exercise[field].strip():
                    raise ValueError(f"阅读路线「{title}」缺少练习字段 {field}")
            question = exercise["question"].strip()
            if question in questions:
                raise ValueError(f"阅读路线「{title}」练习与其他路线重复")
            questions.add(question)
            lesson = self.by_label.get(route.get("section"))
            if not lesson or not lesson.note:
                raise ValueError(f"阅读路线「{title}」没有有效的书稿小节")
            if "research" in route and not (CONTENT / "projects/topics" / f"{route['research']}.md").is_file():
                raise ValueError(f"阅读路线「{title}」找不到对应工程专题")

    # ---- helpers
    def assign_volumes(self) -> None:
        self.volumes = self.bk["volumes"]
        if [n for v in self.volumes for n in v["parts"]] != [p.no for p in self.parts]:
            raise ValueError("分卷必须按课程顺序覆盖每个部分一次")
        for i, volume in enumerate(self.volumes, 1):
            volume.update(id=i, label="Vol. " + roman(i))
            for part in self.parts:
                if part.no in volume["parts"]:
                    part.volume = volume
                    for ch in part.chapters:
                        ch.sources = parse_sources(ch.src) if ch.src else []

    def url(self, path: str) -> str:
        return f"{self.base}{path}"

    def write(self, rel: str, content: str) -> None:
        target = DIST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def page(self, rel: str, template: str, **ctx) -> None:
        ctx.setdefault("path", "/" + rel.replace("index.html", ""))
        ctx.setdefault("title", None)
        content = self.env.get_template(template).render(**ctx)
        # Canonicalize local links embedded in older manuscripts, preserving fragments.
        if self.moved and "/project/" in content:
            content = self.old_link.sub(lambda m: m[1] + self.moved.get(m[2], m[2]), content)
        self.write(rel, content)

    # ---- content loaders
    def load_essays(self, kind: str) -> list[dict]:
        """content/articles（读论文）与 content/projects（做项目）：同一种 Markdown + front matter。"""
        items = []
        d = CONTENT / kind
        for path in sorted(d.glob("*.md")) if d.exists() else []:
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            if meta.get("draft"):
                continue
            slug = meta.get("slug") or re.sub(r"^\d{4}-\d{2}-\d{2}-", "", path.stem)
            date = meta.get("date")
            if isinstance(date, str):
                date = dt.date.fromisoformat(date)
            html_body, toc = render_markdown(body.replace("{{base}}", self.base))
            html_body = annotate_code(body, html_body)
            items.append({
                "slug": slug, "title": meta["title"], "date": date,
                "chapters": [str(c) for c in meta.get("chapters", [])],
                "words": count_words(body), "kb": round(len(body.encode()) / 1024, 1),
                "tags": meta.get("tags", []), "summary": meta.get("summary", ""),
                "math": bool(meta.get("math")), "mermaid": bool(meta.get("mermaid")),
                "html": html_body, "toc": toc, "minutes": reading_minutes(body),
                "text": re.sub(r"\s+", " ", body)[:4000],
                # 读论文：相关论文卡片
                "papers": meta.get("papers", []),
                "lab": meta.get("lab"), "ran": meta.get("ran"),
                "script": "\n\n".join(re.findall(r"^`{3}python\s*\n(.*?)^`{3}", body, re.M | re.S)).strip(),
                # 做项目：状态 / 技术栈 / 仓库
                "status": meta.get("status", "doing"), "stack": meta.get("stack", []), "repo": meta.get("repo", ""),
            })
        items.sort(key=lambda p: p["date"], reverse=True)
        return items

    def capstones(self) -> list[dict]:
        """书里 15.4 / 15.5 两章的每个「项目 N」小节 = 一个毕业项目。"""
        out = []
        for ch in self.chapters:
            if ch.id in ("15.4", "15.5"):
                for sec in ch.sections:
                    out.append({"key": sec.label, "title": sec.title, "sec": sec, "chapter": ch,
                                "goal": next((p.text for p in sec.points if p.text.startswith("目标")), "")})
        return out

    def labs_by_part(self) -> list[dict]:
        return [{"part": pt, "labs": [c for c in pt.chapters if c.lab]} for pt in self.parts]

    def prerequisite(self, text: str) -> str:
        """只链接已有小节，保留版本号和其他纯文本。"""
        def link(m):
            sec = self.by_label.get(m[0])
            if sec is None:
                return m[0]
            return f'<a href="{html.escape(self.sec_url(sec))}">{m[0]} {html.escape(sec.title)}</a>'

        return re.sub(r"(?<![\d.])\d+\.\d+\.\d+(?![\d.])", link, html.escape(text))

    def load_section(self, sec) -> dict | None:
        """content/book/<章 slug>/<小节序号>.md → 这一节的正文。每个知识点对应一个 `## NN 标题 {#nNN}`。
        这就是全书唯一的一套内容：目录、章节页都链接到这里。"""
        ch = sec.chapter
        path = CONTENT / "book" / ch.slug / f"{sec.index}.md"
        if not path.exists():
            return None
        meta, body = split_front_matter(path.read_text(encoding="utf-8"))
        if meta.get("draft"):
            return None
        html_body, toc = render_markdown(body.replace("{{base}}", self.base), figdir=path.parent / "figs")
        html_body = annotate_code(body, html_body)
        html_body = html_body.replace('<div class="footnote">\n<hr>',
                                      '<div class="footnote" role="doc-endnotes"><div class="fn-title">本节注释</div>')
        html_body = re.sub(r'(<a class="footnote-ref" href="[^"]+")>(\d+)</a>',
                           r'\1 role="doc-noteref" aria-label="阅读脚注 \2">\2</a>', html_body)
        html_body = re.sub(r'(<a class="footnote-backref" [^>]*title=")([^"]+)"', r'\1\2" aria-label="\2"', html_body)
        if len(re.findall(r"^\[\^[\w-]+\]:", body, re.M)) != html_body.count('<li id="fn-'):
            raise ValueError(f"{sec.label} 脚注未完整渲染")
        numbers = re.findall(r'<a class="footnote-ref" [^>]*>(\d+)</a>', html_body)
        if list(dict.fromkeys(numbers)) != [str(i + 1) for i in range(len(set(numbers)))]:
            raise ValueError(f"{sec.label} 正文脚注编号不连续，请按首次引用顺序排列定义")
        # 只从本节实际引用的来源挑选精读稿，保留原文链接。
        related = {}
        for url in re.findall(r'<a [^>]*href="(https?://[^"]+)"', html_body):
            match = ARXIV.match(url)
            source = url.split("#")[0].rstrip("/").removesuffix(".pdf").removesuffix(".html")
            key = match[1] if match else EDITIONS.get(source, source)
            if key in self.guides_by_id:
                related[key] = self.guides_by_id[key]
        marks = [t for t in toc if re.fullmatch(r"n\d\d", t["id"])]
        if [t["id"] for t in marks] != [f"n{i:02d}" for i in range(1, len(sec.points) + 1)]:
            raise ValueError(f"{sec.label} 正文知识点锚点必须按顺序与大纲的 {len(sec.points)} 个知识点对应")

        study = path.with_suffix(".study")
        if study.exists():
            html_body = add_studies(study, html_body, sec.label)
        main = MainText()
        main.feed(html_body)
        minutes = reading_minutes(" ".join(main.chunks))
        return {"html": html_body, "toc": toc, "meta": meta, "words": count_words(body),
                "guides": list(related.values()), "prereq": self.prerequisite(meta.get("prereq", "")),
                "minutes": minutes, "text": re.sub(r"\s+", " ", body)[:4000]}

    def sec_url(self, sec) -> str:
        """每一小节都有自己的页面：已撰写是正文，未撰写是大纲占位页。"""
        return self.url(f"/book/{sec.slug}/")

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
        self.env.globals["sec_url"] = self.sec_url

        self.topics = load_topics(self.base, render_markdown, annotate_code)
        # Bind the same reading route at all three entry points.
        studies = {f"{t['slug']}/{p['id']}": p for t in self.topics for p in t['pages'] if p['written']}
        section_routes = {}
        for route in self.paths:
            section = self.by_label[route['section']]
            route['lesson'] = section
            section_routes.setdefault(section.label, []).append(route)
            if 'research' in route:
                study = studies[route['research']]
                route['study'] = study
                study.setdefault('routes', []).append(route)
        written = [s for s in self.sections if s.note]
        first = written[0] if written else self.sections[0]
        self.env.globals["first_read"] = self.sec_url(first)
        known_topics = {topic["slug"] for topic in self.topics}
        for p in self.projects:
            if not p["lab"] or p["lab"].get("topic") not in known_topics:
                raise ValueError(f"{p['slug']} 的动手实验缺少有效的工程专题")
        for topic in self.topics:
            topic["labs"] = [p for p in self.projects if p["lab"] and p["lab"]["topic"] == topic["slug"]]
            for lab in topic["labs"]:
                related = next(p for p in topic["pages"] if p["id"] == lab["lab"]["related"] and p["written"])
                lab["research"] = dict(title=related["title"], url=related["url"], topic=topic["title"])
                source = lab["lab"].get("source")
                if source:
                    lab["paper"] = self.guides_by_id[source]
        self.moved = organize_topics(self.topics)
        for topic in self.topics:
            bind_book(topic, render_markdown)
        # Count each published section or engineering article once after merging deployment.
        engineering = sum(t["written"] for t in self.topics)
        self.env.globals["shelf"] = dict(
            books=len(self.volumes) + len(self.topics),
            series=bool(self.volumes) + bool(self.topics),
            articles=st["written"] + engineering, engineering=engineering,
        )
        self.old_link = re.compile(r'(href="' + re.escape(self.base) + r')(/project/[a-z0-9/-]+/)(?=["?#])')
        labs = {p["slug"]:p for p in self.projects}
        routes = [
            dict(label=label, question=question, section=self.by_label[number],
                 paper=labs[slug]["paper"], experiment=labs[slug])
            for label, question, number, slug in [
                ("注意力", "生成下一个词时，怎样防止模型偷看答案？", "5.2.2", "attention-lab"),
                ("缓存", "只多生成一个词，为什么显存占用突然跳了一格？", "9.2.2", "kv-blocks"),
                ("量化", "把数字存得更短，会改变哪个候选排第一吗？", "9.3.1", "scale-error"),
                ("延迟", "报表显示更快了，为什么用户却等不到回答？", "9.8.3", "deadline-audit"),
            ]
        ]
        self.page("index.html", "home.html", path="/", routes=routes,
                  title=self.nav["home"]["title"], guide_count=len(self.library), topics=self.topics, experiments=self.projects, entries=self.recommendations(written))

        # 书：封面与目录 → 章首页 → 每一小节（已写的是正文，未写的是大纲占位页）
        frontiers = yaml.safe_load((CONTENT / "frontiers.yml").read_text(encoding="utf-8"))
        for group in frontiers:
            group["lab_title"] = labs[group["lab"]]["title"]
            for number, anchor, title, paper, _, project, _ in group["cases"]:
                section = self.by_label[number]
                if not section.note or f'id="{anchor}"' not in section.note["html"]:
                    raise ValueError(f"找不到前沿实验 {number} #{anchor}")
                study = studies[project]
                target = self.sec_url(section) + "#" + anchor
                study["frontier"] = dict(title=title, url=target)
                reading = self.reviews_by_slug.get(paper) or self.guides_by_id[paper]
                reading["frontier"] = dict(title=title, url=target, study=study)
        self.frontiers = frontiers
        self.env.globals["hardware_routes"] = [r for r in self.paths if r.get("research", "").startswith("ai-servers/")]
        self.page("book/index.html", "book_index.html", title=self.nav["book"]["label"], path="/book/",
                  topics=self.topics, capstones=self.capstones(), labs=self.labs_by_part())
        # 保留教材与已发行 PDF 中的计算器链接。
        self.page("static/labs/7-10.html", "moe_step.html", title="MoE Step Time")
        self.page("book/pdf/index.html", "pdf.html", title="Export PDF", path="/book/pdf/", noindex=True)
        for i, ch in enumerate(self.chapters):
            self.page(
                f"book/{ch.slug}/index.html", "chapter.html",
                title=f"{ch.id} {ch.title}", chapter=ch,
                prev=self.chapters[i - 1] if i else None,
                next=self.chapters[i + 1] if i + 1 < len(self.chapters) else None,
                path=f"/book/{ch.slug}/",
                guides=self.guides_by_chapter[ch.id],
                related=[p for p in self.articles if ch.id in p["chapters"]],
                experiments=[p for p in self.projects if ch.id in p["chapters"]],
            )
        for i, sec in enumerate(self.sections):
            ch = sec.chapter
            note = sec.note
            self.page(
                f"book/{sec.slug}/index.html", "section.html",
                title=f"{sec.label} {sec.title}", chapter=ch, sec=sec, note=note,
                routes=section_routes.get(sec.label, []),
                prev_s=self.sections[i - 1] if i else None,
                next_s=self.sections[i + 1] if i + 1 < len(self.sections) else None,
                path=f"/book/{sec.slug}/",
                math=bool(note and note["meta"].get("math", True)),
                mermaid=bool(note and note["meta"].get("mermaid", False)),
                noindex=note is None,
                resources=[(kind, p) for kind, posts in (("article", self.articles), ("project", self.projects))
                           for p in posts if ch.id in p["chapters"]],
            )

        # 开篇退出正式目录，旧书签进入第一课。
        for part in load_parts(CONTENT / "drafts" / "opening"):
            for ch in part.chapters:
                for item in [ch, *ch.sections]:
                    to = f"/book/{first.slug}/"
                    self.write(f"book/{item.slug}/index.html", REDIRECT.format(base=self.base, to=to, path=to))

        # 旧地址保留跳转，避免旧链接 404：/plan/ /about/ → 首页；/posts/ → /article/
        for old, to, frag in (("plan", "/", ""), ("about", "/", ""), ("posts", "/article/", "")):
            self.write(f"{old}/index.html", REDIRECT.format(base=self.base, to=to + frag, path=to, frag=frag))
        for p in self.articles:
            to = f"/article/{p['slug']}/"
            self.write(f"posts/{p['slug']}/index.html", REDIRECT.format(base=self.base, to=to, path=to, frag=""))

        # 读论文
        self.write("papers.json", json.dumps(self.paper_sources, ensure_ascii=False, separators=(",", ":")))
        self.page("article/index.html", "articles.html", title=self.nav["article"]["label"], items=self.articles,
                  guides=self.library, review_count=len(self.reviews), paths=self.paths,
                  path="/article/", main_path=self.main_path, main_count=len(self.main_steps),
                  studies=[p['study'] for p in self.paper_sources if p.get('study')])
        for source in self.paper_sources:
            if 'reading' not in source:
                continue
            reading = source['reading']
            labels = {1: ['首页']}
            for label, number in reading['marks'].items():
                labels.setdefault(number, []).append(label)
            context = dict(source=source, self_read=True, jumps=sorted(labels.items()),
                           guide=dict(reading, acl=source['id'].startswith('https://aclanthology.org/')),
                           related=[c for c in self.chapters if c.id in source['chapters']])
            self.page(f"article/source/{reading['slug']}/index.html", "source.html",
                      title=source['title'] + " · 原文自读", noindex=True, **context)
            review = self.reviews_by_slug.get(reading['slug'])
            if review:
                self.page(f"article/{review['slug']}/index.html", "source.html",
                          title=review["question"], review=review,
                          routes=self.routes_by_paper.get(review["slug"], []), **context)
        for i, g in enumerate(self.guides):
            bilingual = None
            if g["slug"] == "1301.3781":
                bilingual = yaml.safe_load((CONTENT / "bilingual/1301.3781.yml").read_text(encoding="utf-8"))
                translations = bilingual["notes"]
                if bilingual["version"] != g["version"] or set(translations) != {n["id"] for n in g["notes"]}:
                    raise ValueError("word2vec 译文与 PDF 版本或批注编号不一致")
                for j, note in enumerate(g["notes"]):
                    entry = translations[note["id"]]
                    entry["index"] = j
                    if not entry["summary"] or not entry["zh"] or not entry["marks"]:
                        raise ValueError(f"缺少提要、译文或标注 {note['id']}")
                    if not 0 <= entry["start"] < 100 or entry.get("continuation", note["id"]) not in translations:
                        raise ValueError(f"段首或续段定位有误 {note['id']}")
                    if "continuation" in entry:
                        translations[entry["continuation"]]["tail"] = entry["zh"]
                    sentences = re.findall(r"[^。！？]+[。！？]?", entry["zh"])
                    for mark in entry["marks"]:
                        number = mark.get("sentence")
                        if not isinstance(number, int) or not 1 <= number <= len(sentences):
                            raise ValueError(f"词组缺少对应译句 {note['id']} · {mark['en']}")
                        mark["context"] = sentences[number-1].strip()
                        for x, y, w, h in mark["boxes"]:
                            if not (0 <= x < x+w <= 100 and 0 <= y < y+h <= 100 and h < 4):
                                raise ValueError(f"原文短语标注范围异常 {note['id']}")
            self.page(f"article/{g['slug']}/index.html", "paper.html", title=f"{g['name']} · {g['question']}",
                      path=f"/article/{g['slug']}/", guide=g, math=True, bilingual=bilingual,
                      routes=self.routes_by_paper.get(g['slug'], []),
                      main_step=self.main_steps.get(g['slug']), main_count=len(self.main_steps),
                      experiments=[p for p in self.projects if p.get("paper") is g],
                      companion=self.guides_by_id.get(g.get('related')),
                      previous=self.guides[i-1] if i else None,
                      following=self.guides[i+1] if i+1 < len(self.guides) else None,
                      next_core=next((a for a in self.guides[i+1:] if a['level']=='核心'), None),
                      related=[c for c in self.chapters if c.id in g['chapters']])
        for i, p in enumerate(self.articles):
            self.page(
                f"article/{p['slug']}/index.html", "article.html", title=p["title"], post=p,
                prev=self.articles[i + 1] if i + 1 < len(self.articles) else None,
                next=self.articles[i - 1] if i else None,
                path=f"/article/{p['slug']}/",
                related=[c for c in self.chapters if c.id in p["chapters"]],
            )

        # 每个专题拥有独立的动手实验顺序。
        build_research(self, self.topics)
        for old, target in self.moved.items():
            self.write(old.strip("/") + "/index.html", REDIRECT.format(base=self.base, to=target, path=target))
        self.page("project/index.html", "projects.html", title=self.nav["project"]["label"])
        by_topic = {lab["slug"]: topic for topic in self.topics for lab in topic["labs"]}
        for p in self.projects:
            if p["script"]:
                self.write(f"{p['url'].strip('/')}/{p['slug']}.py", p["script"] + "\n")
            self.page(
                p["url"].strip("/") + "/index.html", "project.html", title=p["title"], post=p,
                path=p["url"], topic=by_topic[p["slug"]],
                related=[c for c in self.chapters if c.id in p["chapters"]],
            )

        # 其他独立页面
        for path in (CONTENT / "pages").glob("*.md"):
            if path.stem == "home":
                continue
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            body_html, toc = render_markdown(body)
            self.page(f"{path.stem}/index.html", "page.html", title=meta["title"], body=body_html, toc=toc, path=f"/{path.stem}/")
        self.page("404.html", "404.html", title="Page Not Found", path="/404.html", noindex=True)

        # 机器可读产物
        rows = self.search_index()
        self.write("search.json", json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
        # 全量索引保留批注的永久链接。常规搜索只需目录、要点和内容摘要。
        self.write("catalog.json", json.dumps([r for r in rows if r["k"] != "批注"],
                                              ensure_ascii=False, separators=(",", ":")))
        # Group by paper so each repeated URL, paper name and field name is stored once.
        # Keep search.json as a compatible fallback for older browsers and external tools.
        groups = [[self.url(f"/article/{g['slug']}/#note-"), g["name"],
                   [[n["id"], n["heading"], f"第 {n['page']} 页 · {n['ref']}", n["text"]]
                    for n in g["notes"]]] for g in self.guides]
        payload = json.dumps(groups, ensure_ascii=False, separators=(",", ":")).encode()
        (DIST / "notes-v1.json.gz").write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
        self.write("editions.json", "{}")  # make_pdf.py 校验成功后填入可下载的册目和大小
        self.write("reader.json", json.dumps(self.reader_manifest(), ensure_ascii=False, separators=(",", ":")))
        self.write("feed.xml", self.feed())
        self.write("sitemap.xml", self.sitemap())
        self.write("robots.txt", f"User-agent: *\nAllow: /\nSitemap: {self.cfg['url']}/sitemap.xml\n")
        self.write(".nojekyll", "")

        print(f"built → {DIST}  | {st} | articles={len(self.articles)} labs={len(self.projects)} written={st['written']}/{st['sections']} sections")

    def syntax_css(self) -> str:
        light = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
        # 深化浅色代码块的数字、类型名、注释等前景色，保留原有的语法分组。
        inks = {
            "#40A070": "#156A51", "#0E84B5": "#08668A", "#BB60D5": "#8A419F",
            "#60A0B0": "#47646D", "#60ADD5": "#126385", "#70A0D0": "#365F92",
            "#00A000": "#166924", "#D55537": "#AD3820", "#C65D09": "#994807",
            "#F00": "#B62929", "#888": "#576271", "#BBB": "#636C7E",
            "#4070A0": "#345F8A", "#517918": "#48680C",
        }
        light = re.sub(r"(?<= color: )#[A-Fa-f0-9]+", lambda m: inks.get(m[0].upper(), m[0]), light)
        dark = HtmlFormatter(style="github-dark").get_style_defs('[data-theme="dark"] .codehilite')
        return f"/* generated */\n{light}\n{dark}\n"

    def recommendations(self, written) -> list[dict]:
        """交错展示正文、笔记、实验，首屏不推荐尚未成文的大纲。"""
        groups = [[dict(kind="全书", title=s.title, url=self.sec_url(s), label=s.label,
                        minutes=s.note["minutes"], summary=s.note["meta"].get("summary", s.chapter.goal),
                        art=s.note["meta"].get("art", "tensor")) for s in sorted(written, key=lambda s: s.note["meta"].get("featured", 99))]]
        featured = [t["labs"][0] for t in self.topics if t["labs"]]
        for items, category, path in [(self.articles, "论文", "article"), (featured, "实验", "project")]:
            groups.append([dict(kind=category, title=p["title"], url=self.url(f"/{path}/{p['slug']}/"),
                                label=p["date"], minutes=(p["lab"] or {}).get("minutes", p["minutes"]), summary=p["summary"],
                                art=p["slug"]) for p in items])
        return [g[i] for i in range(3) for g in groups if i < len(g)]

    def reader_manifest(self) -> dict:
        """全屏阅读器 / PDF 导出用的阅读顺序：每章 = 章首页 + 它的各小节。"""
        units, parts = [], []
        for part in self.parts:
            chs = []
            for ch in part.chapters:
                first = len(units)
                units.append({"u": f"/book/{ch.slug}/", "t": f"{ch.id} {ch.title}", "k": "c", "v": part.volume["id"], "c": ch.slug})
                for sec in ch.sections:
                    units.append({"u": f"/book/{sec.slug}/", "t": f"{sec.label} {sec.title}", "k": "s",
                                  "v": part.volume["id"], "c": ch.slug, "w": 1 if sec.note else 0})
                chs.append({"id": ch.id, "t": ch.title, "i": first, "n": len(ch.sections), "s": ch.slug})
            parts.append({"v": part.volume["id"], "r": roman(part.no), "t": part.title, "ch": chs})
        return {"units": units, "parts": parts, "volumes": self.volumes}

    def search_index(self) -> list[dict]:
        idx = []
        for c in self.chapters:
            if c.lab:
                idx.append({"t":c.lab,"k":"实验","u":self.url(f"/book/#lab-{c.slug}"),
                            "s":f"章末实验 · {c.id} {c.title}"})
            idx.append({"t": f"{c.id} {c.title}", "u": self.url(f"/book/{c.slug}/"), "k": "章", "s": c.part.title})
            for s in c.sections:
                idx.append({"t": f"{s.label} {s.title}", "u": self.url(f"/book/{s.slug}/"), "k": "节",
                            "s": f"{c.id} {c.title}" + (" · 正文" if s.note else " · 大纲"), "x": s.note["text"][:160] if s.note else ""})
                if s.note and s.note["meta"].get("case_topic"):
                    case = next(t["name"] for t in s.note["toc"] if t["id"] == "bookcase")
                    idx.append({"t":case, "u":self.sec_url(s)+"#bookcase", "k":"案例",
                                "s":f"贯穿案例 · {s.label} " + s.note["meta"]["case_topic"]})
                for n, p in enumerate(s.points, 1):
                    idx.append({"t": p.text, "u": self.url(f"/book/{s.slug}/#n{n:02d}"), "k": "点",
                                "s": f"{c.id} {c.title} › {s.title}" + (" · 正文" if s.note else " · 大纲")})
        for group in self.frontiers:
            for number, anchor, title, *_ in group["cases"]:
                idx.append({"t": title, "u": self.sec_url(self.by_label[number])+"#"+anchor,
                            "k": "案例", "s": f"前沿实验 · {number} {group['title']}"})
        for r in self.reviews:
            idx.append({"t": r["question"], "k": "精读", "s": r["topic"] + " · 专题精读",
                        "u": self.url(f"/article/{r['slug']}/"),
                        "x": " ".join([r["title"], r["authors"], r["slug"], r["overview_text"], r["quiz"]])})
        idx.append({"t": "我的阅读路线 · " + self.main_path["title"], "k": "路线",
                    "u": self.url("/article/#paths"), "s": f"作者推荐 · {len(self.main_steps)} 篇",
                    "x": " ".join(step["paper"]["name"] for step in self.main_steps.values())})
        for route in self.paths:
            idx.append({"t": route["title"], "k": "路线",
                        "u": self.url(f"/article/#{route['anchor']}"),
                        "s": f"专题对读 · {len(route['sequence'])} 篇",
                        "x": " ".join(g.get("name", g["question"]) for g, _ in route["sequence"]) + " " +
                             route.get("practice", {}).get("question", "")})
        for g in self.guides:
            idx.append({"t": g["name"]+" · "+g["question"],"u": self.url(f"/article/{g['slug']}/"),
                        "k":"精读","s":g["track"],"x":" ".join([g["title"], g["authors"], g["slug"], g["overview_text"]])})
            for note in g["notes"]:
                idx.append({"t": note["heading"], "k": "批注",
                            "u": self.url(f"/article/{g['slug']}/#note-{note['id']}"),
                            "s": f"{g['name']} · 第 {note['page']} 页 · {note['ref']}",
                            "x": note["text"]})
        for p in self.articles:
            idx.append({"t": p["title"], "u": self.url(f"/article/{p['slug']}/"), "k": "论文",
                        "s": " ".join(p["tags"]), "x": p["summary"]})
        for p in self.projects:
            idx.append({"t": p["title"], "u": self.url(p["url"]),
                        "k": "实验",
                        "s": " ".join(p["tags"] + p["stack"]), "x": p["summary"]})
        for topic in self.topics:
            entries = search_rows(topic, self.base)
            if topic["slug"] == "ai-servers":
                for entry in entries:
                    entry["k"] = "算力"
            idx.extend(entries)
        return idx

    def feed(self) -> str:
        items = []
        for p in self.articles[:20]:
            link = f"{self.cfg['url']}/article/{p['slug']}/"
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
        urls = ["/", "/book/", "/article/", "/project/"]
        urls += [f"/book/{c.slug}/" for c in self.chapters]
        urls += [f"/book/{s.slug}/" for s in self.sections if s.note]
        urls += [f"/article/{p['slug']}/" for p in self.articles + self.library]
        urls += [p["url"] for p in self.projects]
        urls += [f"/{p.stem}/" for p in (CONTENT / "pages").glob("*.md") if p.stem != "home"]
        for topic in self.topics:
            urls.append(topic["url"])
            urls.extend(g["url"] for g in topic["groups"])
            urls.extend(p["url"] for p in topic["pages"] if p["written"])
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
    check_links()


if __name__ == "__main__":
    main()
