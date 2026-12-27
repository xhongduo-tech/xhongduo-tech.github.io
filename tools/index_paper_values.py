"""为专题精读的「证据」段生成页内数字查找索引。只收录原页唯一的精确字面匹配。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pypdfium2 as pdf

from build import ROOT, Site
from close_reads import LITERAL, VALUES


def locate(page, text, value):
    """Use PDFium character indices rather than offsets in a normalized Python string."""
    search = text.search(value)
    try:
        hit = search.get_next()
        if not hit or search.get_next():
            return
    finally:
        search.close()
    start, length = hit
    if length != len(value) or text.get_text_range(start, length) != value:
        return
    end = start + length
    before = text.get_text_range(start - 1, 1) if start else ""
    after = text.get_text_range(end, 1) if end < text.count_chars() else ""
    if before and (before.isalnum() or before in ".+−–-,"):
        return
    if after and (after.isalnum() or after == "." and end + 1 < text.count_chars()
                  and text.get_text_range(end + 1, 1).isdigit()):
        return
    # Reject rotated pages, disjoint glyphs, superscript fragments and off-page text.
    if page.get_rotation():
        return
    left, bottom, right, top = page.get_bbox()
    glyphs = [text.get_charbox(i) for i in range(start, end)]
    x = min(g[0] for g in glyphs)
    y = min(g[1] for g in glyphs)
    w = max(g[2] for g in glyphs) - x
    h = max(g[3] for g in glyphs) - y
    if not (left <= x < x+w <= right and bottom <= y < y+h <= top and 3 <= h <= 19):
        return
    if not .27 * length <= w/h <= 1.2 * length:
        return
    if any(a[0] >= b[0] or b[0] - a[2] > .6*h for a, b in zip(glyphs, glyphs[1:])):
        return
    width, height = right-left, top-bottom
    return [round(v*100, 3) for v in ((x-left)/width, (top-y-h)/height, w/width, h/height)]


def index_values(folder):
    site = Site()
    editions = {s["reading"]["slug"]: s["reading"] for s in site.paper_sources if s.get("reading")}
    for review in sorted(site.reviews, key=lambda r: r["slug"]):
        evidence = review["sections"][1]
        candidates = list(dict.fromkeys(v for v in LITERAL.findall(evidence["text"]) if len(v) >= 4))
        if not candidates:
            continue
        slug = review["slug"]
        source = editions[slug]
        local = ROOT / "static/acl" if "aclanthology.org/" in source["pdf"] else folder
        path = local / (slug + ".pdf")
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"{slug} 原文版本不符")
        number = evidence["page"]
        matches = {}
        with pdf.PdfDocument(path) as doc:
            page = doc[number-1]
            text = page.get_textpage()
            for value in candidates:
                box = locate(page, text, value)
                if box:
                    matches[value] = box
                    if len(matches) == 3:
                        break
            text.close()
            page.close()
        if matches:
            yield slug, dict(page=number, sha256=source["sha256"], matches=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="固定版 PDF 缓存目录")
    parser.add_argument("--write", action="store_true", help="覆盖索引，默认只核查")
    args = parser.parse_args()
    entries = dict(index_values(args.folder))
    rows = [f'  "{slug}": {json.dumps(row)}' for slug, row in entries.items()]
    formatted = "{\n" + ",\n".join(rows) + "\n}\n"
    print(f"{len(entries)} 篇，{sum(len(row['matches']) for row in entries.values())} 个原页唯一小数")
    if args.write:
        VALUES.write_text(formatted, encoding="utf-8")
    elif formatted != VALUES.read_text(encoding="utf-8"):
        raise SystemExit("页内数字索引有变化，请核对稿件和 PDF 版本后用 --write 更新")
