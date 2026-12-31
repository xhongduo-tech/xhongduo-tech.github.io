#!/usr/bin/env python3
"""Books 专题阅读，content/projects/topics/<专题>/ → /book/<专题>/…

目录结构：
    content/projects/topics/<slug>/topic.yml     专题元信息 + 研究地图（分组与页面顺序）
    content/projects/topics/<slug>/<页面 id>.md   页面正文（front matter + Markdown）
    content/projects/topics/<slug>/figs/*.svg     专题插图（由 tools/make_figs_*.py 生成）

topic.yml 里列出、但还没有 .md 的页面会生成「大纲占位页」：研究计划先公开，正文写好自动替换。
以原专题标识解析稿件和阅读进度，构建时合并目录并生成 Books 下的专题页面。
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
DIST = ROOT / "dist"
TOPICS = CONTENT / "projects" / "topics"

PAGE_ID_RE = re.compile(r"^[\w-]+$")
RWIDGET_RE = re.compile(r"^\{\{rwidget:([\w-]+)\s*\|\s*(.+?)\}\}\s*$", re.M)
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
STATUS = {"idea": "想法", "doing": "进行中", "done": "已完成"}


def split_front_matter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        return yaml.safe_load(fm) or {}, body.lstrip("\n")
    return {}, text


def count_words(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) + len(re.findall(r"[A-Za-z0-9_]+", text))


def reading_minutes(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, round(cjk / 350 + words / 220))


def parse_sources(raw: str) -> list[dict]:
    """"> src:" 行 -> [{text, url?}]；条目以 " · " 分隔，可写成 Markdown 链接。"""
    items = []
    for part in [x.strip() for x in raw.split(" · ") if x.strip()]:
        m = LINK_RE.fullmatch(part)
        items.append({"text": m.group(1), "url": m.group(2)} if m else {"text": part, "url": None})
    return items


def flatten_toc(tokens, out: list | None = None) -> list[dict]:
    out = [] if out is None else out
    for t in tokens or []:
        out.append({"id": t["id"], "name": t["name"], "level": t["level"]})
        flatten_toc(t.get("children"), out)
    return out


def render_body(body: str, figdir: Path, render_markdown, annotate_code) -> tuple[str, list[dict]]:
    """复用站点渲染器；额外支持 {{rwidget:名字|图注}}（由 static/js/research.js 挂载）。"""
    widgets: list[tuple[str, str]] = []

    def take(m: re.Match) -> str:
        widgets.append((m.group(1), m.group(2)))
        return f"\nXRWPH{len(widgets) - 1}XRWPH\n"

    text = RWIDGET_RE.sub(take, body)
    html_body, toc = render_markdown(text, figdir=figdir)
    html_body = annotate_code(text, html_body)

    def put(m: re.Match) -> str:
        i = int(m.group(1))
        name, cap = widgets[i]
        return (f'<figure class="fig widget" id="rfig-{i + 1}" data-rwidget="{name}"><div class="w-mount">'
                f"<noscript>这是一个交互组件，需要启用 JavaScript。</noscript></div>"
                f"<figcaption><b>交互</b>　{html.escape(cap)}</figcaption></figure>")

    html_body = re.sub(r"<p>XRWPH(\d+)XRWPH</p>", put, html_body)
    return html_body, flatten_toc(toc)


def load_topic(tdir: Path, base: str, render_markdown, annotate_code) -> dict:
    cfg = yaml.safe_load((tdir / "topic.yml").read_text(encoding="utf-8")) or {}
    slug = cfg.get("slug") or tdir.name
    if not PAGE_ID_RE.fullmatch(slug):
        raise ValueError(f"专题 slug 不合法：{slug}")
    figdir = tdir / "figs"
    topic = {
        "slug": slug, "url": f"/project/{slug}/",
        "title": cfg["title"], "title_en": cfg.get("title_en", cfg["title"]),
        "subtitle": cfg.get("subtitle", ""),
        "status": cfg.get("status", "doing"),
        "status_label": STATUS.get(cfg.get("status", "doing"), cfg.get("status", "doing")),
        "started": str(cfg.get("started", "")), "updated": str(cfg.get("updated", "")),
        "summary": cfg.get("summary", ""), "tags": cfg.get("tags", []),
        "questions": cfg.get("questions", []), "scope": cfg.get("scope", []),
        "order": cfg.get("order", 99), "prereq": cfg.get("prereq", []), "prereq_topics": [],
        "sources": parse_sources(cfg["src"]) if cfg.get("src") else [],
        "hero": "", "hero_caption": cfg.get("hero_caption", ""),
        "groups": [], "pages": [],
    }
    seen: set[str] = set()
    for gi, g in enumerate(cfg.get("groups", []), 1):
        group = {"id": g.get("id") or f"g{gi}", "index": gi, "title": g["title"],
                 "blurb": g.get("blurb", ""), "pages": []}
        for pi, entry in enumerate(g.get("pages", []), 1):
            if isinstance(entry, str):
                entry = {"id": entry}
            pid = entry["id"]
            if not PAGE_ID_RE.fullmatch(pid) or pid in seen:
                raise ValueError(f"专题 {slug} 的页面 id 不合法或重复：{pid}")
            seen.add(pid)
            page = {
                "id": pid, "no": f"{gi}.{pi}", "url": f"/project/{slug}/{pid}/", "group": group,
                "title": entry.get("title", pid), "points": entry.get("points", []), "figdir": figdir,
                "plan_minutes": entry.get("minutes"), "written": False, "summary": "",
                "minutes": entry.get("minutes", 0), "words": 0, "html": "", "toc": [],
                "sources": [], "verified": "", "updated": "", "math": True, "mermaid": False,
                "ran": "", "tags": [], "text": "", "see_also": entry.get("see_also", []),
                "see_also_links": [],
            }
            path = tdir / f"{pid}.md"
            if path.exists():
                meta, body = split_front_matter(path.read_text(encoding="utf-8"))
                if not meta.get("draft"):
                    body = body.replace("{{base}}", base)
                    html_body, toc = render_body(body, figdir, render_markdown, annotate_code)
                    page.update(
                        written=True, title=meta.get("title") or page["title"],
                        summary=meta.get("summary", ""), html=html_body, toc=toc,
                        minutes=reading_minutes(body), words=count_words(body),
                        sources=parse_sources(meta["src"]) if meta.get("src") else [],
                        verified=str(meta.get("verified", "")), updated=str(meta.get("updated", "")),
                        math=bool(meta.get("math", True)), mermaid=bool(meta.get("mermaid", False)),
                        ran=meta.get("ran", ""), tags=meta.get("tags", []),
                        see_also=meta.get("see_also", entry.get("see_also", [])),
                        text=re.sub(r"\s+", " ", body)[:4000])
            group["pages"].append(page)
            topic["pages"].append(page)
        topic["groups"].append(group)

    topic["written"] = sum(1 for p in topic["pages"] if p["written"])
    topic["total"] = len(topic["pages"])
    topic["minutes"] = sum(p["minutes"] for p in topic["pages"] if p["written"])
    topic["plan_minutes"] = sum(p["plan_minutes"] or 0 for p in topic["pages"])
    topic["pct"] = round(100 * topic["written"] / max(topic["total"], 1))
    hero = cfg.get("hero")
    if hero and (figdir / f"{hero}.svg").exists():
        topic["hero"] = (figdir / f"{hero}.svg").read_text(encoding="utf-8").strip()
    return topic


def search_rows(topic: dict, base: str) -> list[dict]:
    rows = [{"t": topic["title"], "u": base + topic["url"], "k": "图书",
             "s": topic["subtitle"], "x": topic["summary"]}]
    for g in topic["groups"]:
        rows.append({"t": g["name"], "u": base + g["url"], "k": "章",
                     "s": f"{topic['title']} · 第 {g['index']} 章", "x": g["intro"]})
        for p in g["pages"]:
            rows.append({"t": p["heading"], "u": base + p["lesson_url"], "k": "节",
                         "s": f"{topic['title']} · {p['no']}", "x": p["lesson_text"]})
    for p in topic["pages"]:
        if not p["written"]:
            continue
        rows.append({"t": p["title"], "u": base + p["url"], "k": "研究",
                     "s": f"{topic['title']} › {p['group']['name']}",
                     "x": p["summary"] or p["text"][:160]})
        for h in p["toc"]:
            if h["level"] <= 3:
                rows.append({"t": h["name"], "u": f"{base}{p['url']}#{h['id']}", "k": "要点",
                             "s": f"{topic['title']} › {p['title']}"})
    return rows


def load_topics(base, render_markdown, annotate_code) -> list[dict]:
    """解析专题、前置关系与跨专题链接，供全站构建复用。"""
    if not TOPICS.exists():
        return []
    topics = [load_topic(d, base, render_markdown, annotate_code)
              for d in sorted(TOPICS.iterdir()) if d.is_dir() and (d / "topic.yml").exists()]

    topics.sort(key=lambda t: (t["order"], t["slug"]))
    by_slug = {t["slug"]: t for t in topics}
    index = {(t["slug"], p["id"]): (t, p) for t in topics for p in t["pages"]}
    for t in topics:
        for p in t["pages"]:
            links = []
            for ref in p["see_also"] or []:
                if isinstance(ref, str) and "/" in ref:
                    hit = index.get(tuple(ref.split("/", 1)))
                    if hit:
                        tt, pp = hit
                        links.append({"title": pp["title"], "url": pp["url"], "topic": tt["title"],
                                      "no": pp["no"], "written": pp["written"]})
            p["see_also_links"] = links
    for t in topics:
        t["prereq_topics"] = [{"slug": s, "title": by_slug[s]["title"], "url": by_slug[s]["url"]}
                              for s in t["prereq"] if s in by_slug]

    return topics


def organize_topics(topics):
    """Combine the reading order without changing manuscript IDs or saved progress."""
    by_slug = {t["slug"]: t for t in topics}
    book, inference, deploy = (by_slug[k] for k in ("ai-servers", "llm-inference", "inference-deployment"))
    moved = {}
    for topic in topics:
        for p in topic["pages"]:
            p["read_key"] = topic["slug"] + "/" + p["id"]
        for lab in topic["labs"]:
            lab["url"] = f"/project/{lab['slug']}/"
    def relocate(item, url):
        moved[item["url"]] = url
        item["url"] = url
    for topic in (book, inference):
        relocate(topic, f"/book/{topic['slug']}/")
        for p in topic["pages"]:
            relocate(p, topic["url"] + p["id"] + "/")
    moved[deploy["url"]] = inference["url"]
    for p in deploy["pages"]:
        relocate(p, inference["url"] + p["id"] + "/")
    for key in ("groups", "pages", "labs", "questions", "sources", "scope"):
        inference[key].extend(deploy[key])
    for key in ("groups", "pages"):
        if len({item["id"] for item in inference[key]}) != len(inference[key]):
            raise ValueError(f"合并推理与部署遇到重复编号 {key}")
    for key in ("written", "total", "minutes", "plan_minutes"):
        inference[key] += deploy[key]
    for gi, group in enumerate(inference["groups"], 1):
        group["index"] = gi
        for pi, p in enumerate(group["pages"], 1):
            p["no"] = f"{gi}.{pi}"
    inference.update(title="大模型推理算法与部署实战", title_en="Inference & Deployment",
                     subtitle="从推理引擎到部署、压测与服务验收",
                     summary="从一条请求的显存和时间开销出发，理解推理引擎的实现，再把模型部署到服务器、边缘设备或云上，验证交付质量。",
                     tags=list(dict.fromkeys(inference["tags"] + deploy["tags"])),
                     updated=max(inference["updated"], deploy["updated"]))
    topics.remove(deploy)
    lookup = {p["url"]: (t,p) for t in topics for p in t["pages"]}
    for topic in topics:
        for p in topic["pages"]:
            for link in p["see_also_links"]:
                target, article = lookup[moved.get(link["url"], link["url"])]
                link.update(topic=target["title"], url=article["url"], no=article["no"])
        for lab in topic["labs"]:
            relocate(lab, topic["url"] + "labs/" + lab["slug"] + "/")
            ref = lab["research"]
            ref.update(topic=topic["title"], url=moved.get(ref["url"],ref["url"]))
    return moved


def build_research(site, topics) -> None:
    for t in topics:
        site.page(t["url"].strip("/") + "/index.html", "research.html",
                  title=t["title"], topic=t, path=t["url"])
        for i, group in enumerate(t["groups"]):
            site.page(group["url"].strip("/") + "/index.html", "engineering_chapter.html",
                      title=f"{group['name']} · {t['title']}", topic=t, group=group,
                      prev=t["groups"][i-1] if i else None,
                      next=t["groups"][i+1] if i+1 < len(t["groups"]) else None,
                      path=group["url"])
        for i, p in enumerate(t["pages"]):
            site.page(p["url"].strip("/") + "/index.html", "research_page.html",
                      title=f"{p['no']} {p['title']}", topic=t, page=p,
                      prev=t["pages"][i - 1] if i else None,
                      next=t["pages"][i + 1] if i + 1 < len(t["pages"]) else None,
                      path=p["url"], noindex=not p["written"])

    print("专题研究：" + "，".join(f"{t['title']} {t['written']}/{t['total']} 页" for t in topics))
