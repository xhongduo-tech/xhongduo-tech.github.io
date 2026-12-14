"""Check local links, anchors and generated indexes after building the site."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from xml.etree import ElementTree

import yaml

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        for attr in ("href", "src"):
            if attrs.get(attr):
                self.links.add(attrs[attr])


def check_links():
    base = yaml.safe_load((ROOT / "site.yml").read_text())["base_path"].rstrip("/")
    pages = {}
    for path in DIST.rglob("*.html"):
        uri = base + "/" + path.relative_to(DIST).as_posix().removesuffix("index.html")
        pages[uri] = Page(path)
    errors = set()
    targets = set()

    def check(origin, url):
        ref = urlsplit(urljoin(origin, url))
        if ref.scheme or ref.netloc:
            return
        name = unquote(ref.path)
        target = pages.get(name)
        if target is None:
            if not name.startswith(base + "/") or not (DIST / name[len(base)+1:]).is_file():
                errors.add(f"{origin} → {url}")
        elif ref.fragment and unquote(ref.fragment) not in target.ids:
            errors.add(f"{origin} → {url}")
        targets.add((name, ref.fragment))

    units = json.loads((DIST / "reader.json").read_text())["units"]
    # pdf.js assembles these section elements at runtime from the manifest.
    for unit in units:
        check("/reader.json", base + unit["u"])
        pages[base + "/book/pdf/"].ids.add("u-" + unit["u"].removeprefix("/book/").strip("/").replace("/", "-"))
    for name, page in pages.items():
        for link in page.links:
            check(name, link)
    for row in json.loads((DIST / "search.json").read_text()):
        check("/search.json", row["u"])
    for name in ("feed.xml", "sitemap.xml"):
        ElementTree.parse(DIST / name)
    if errors:
        raise SystemExit("站内链接失效\n" + "\n".join(sorted(errors)))
    print(f"校验通过，{len(pages)} 个 HTML 页面，{len(targets)} 个站内目标，RSS 和 sitemap 格式正常")


if __name__ == "__main__":
    check_links()
