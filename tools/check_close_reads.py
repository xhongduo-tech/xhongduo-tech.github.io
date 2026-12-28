"""核对专题精读对应的本地 PDF。缓存目录只读，不会从网络下载或发布论文。"""
import argparse
import hashlib
from pathlib import Path

import pypdfium2 as pdf
from build import ROOT, Site
from index_paper_values import locate


def check(folder):
    site = Site()
    readings = {s["reading"]["slug"]: s["reading"] for s in site.paper_sources if s.get("reading")}
    errors = []
    total = refs = extra = 0
    for review in site.reviews:
        slug = review["slug"]
        source = readings[slug]
        local = ROOT / "static/acl" if "aclanthology.org/" in source["pdf"] else folder
        path = local / (slug + ".pdf")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            errors.append(f"{slug} 缺少原文或版本不符 {source['pdf']}")
            continue
        with pdf.PdfDocument(path) as doc:
            if len(doc) != source["pages"]:
                errors.append(f"{slug} 页数不符")
                continue
            total += len(doc)
            parts = [*review["sections"], review["check"]]
            links = [n for part in parts for n in part["refs"]] + review["quiz_refs"]
            extra += len(links)
            for part in parts + [{"page": n} for n in links]:
                number = part["page"]
                page = doc[number-1]
                try:
                    text = page.get_textpage()
                    try:
                        if not text.get_text_bounded().strip():
                            errors.append(f"{slug} P.{number} 未提取到文字，请人工检查")
                        if "cue" in part and locate(page, text, part["cue"]) != part["box"]:
                            errors.append(f"{slug} P.{number} 复核短语与原文的定位不符")
                    finally:
                        text.close()
                finally:
                    page.close()
                refs += 1
    print(f"{len(site.reviews)} 篇，{total} 页，{refs} 处定位（含 {extra} 处补充引用），{len(errors)} 个问题")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="固定版本 PDF 所在目录，文件名为 <slug>.pdf")
    check(parser.parse_args().folder)
