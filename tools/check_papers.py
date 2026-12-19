"""Check guide locations against the original versioned PDFs kept outside the site."""
import argparse
import hashlib
import shutil
from pathlib import Path

import pypdfium2 as pdf
from curriculum import load_parts
from papers import ROOT, load_guides


def check(folder, cache):
    chapters = [c for p in load_parts(ROOT / "content/curriculum") for c in p.chapters]
    guides = load_guides(chapters)
    errors = []
    total = 0
    for g in guides:
        ident = f"{g['slug']}v{g['version']}"
        path = folder / (ident + ".pdf")
        if not path.exists():
            errors.append(f"{ident} 缺少原文 {g['pdf']}")
            continue
        with pdf.PdfDocument(path) as doc:
            if len(doc) != g["pages"]:
                errors.append(f"{ident} PDF 有 {len(doc)} 页，标记为 {g['pages']} 页")
                continue
            for i, n in enumerate(g["notes"], 1):
                total += 1
                page = doc[n["page"] - 1]
                w, h = page.get_size()
                x, y, width, height = n["box"]
                textpage = page.get_textpage()
                excerpt = textpage.get_text_bounded(
                    left=x*w/100, top=h*(1-y/100),
                    right=(x+width)*w/100, bottom=h*(1-(y+height)/100))
                textpage.close()
                page.close()
                if not excerpt.strip():
                    errors.append(f"{ident} 第 {i} 条批注框未检出文本，需检查图像或坐标")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != g["sha256"]:
            errors.append(f"{ident} 文件内容与批注时不同")
        if cache:
            target = ROOT / ".paper-cache" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(path, target)
    print(f"{len(guides)} 篇精读，已检查 {total} 个高亮区域")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / ".paper-cache")
    parser.add_argument("--cache", action="store_true", help="将精读使用的原文保留在本机 .paper-cache")
    args = parser.parse_args()
    check(args.folder, args.cache)
