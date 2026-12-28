"""Refresh Chinese screen fonts from the two original Adobe SC OTFs. See README."""
import argparse
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "static/fonts"


def characters():
    # 部分字体会保留集合关系符号的镜像字形，补齐双向符号，保持两种字重一致。
    requested = set(map(ord, "⊂⊃⊆⊇"))
    for directory in ("content", "templates", "static/css", "static/js"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in {".study", ".md", ".psv", ".yml", ".svg", ".html", ".css", ".js"} and "drafts" not in path.parts:
                requested.update(ord(c) for c in path.read_text(encoding="utf-8") if ord(c) > 127)
    return requested


def refresh(source, target, family, weight, chars):
    dest = FONTS / f"source-han-{target}.woff2"
    original = TTFont(source, recalcTimestamp=False)
    if original["OS/2"].usWeightClass != weight:
        raise ValueError(f"Unexpected weight in {source}")
    required = set(TTFont(dest).getBestCmap()) | (chars & set(original.getBestCmap()))
    missing = required - set(original.getBestCmap())
    if missing:
        raise ValueError(f"Original missing characters {sorted(missing)}")
    options = subset.Options()
    options.layout_features = ["kern", "liga", "palt"]
    options.hinting = False
    sub = subset.Subsetter(options=options)
    sub.populate(unicodes=required)
    sub.subset(original)
    # OFL reserved font name. Use the site's own family for modified subsets.
    for name in original["name"].names:
        if name.nameID in (1, 2, 3, 4, 6, 16, 17):
            value = "Regular" if name.nameID in (2, 17) else family
            name.string = value.encode(name.getEncoding())
    cff = original["CFF "].cff
    top = cff.topDictIndex[0]
    cff.fontNames[:] = [family]
    top.FamilyName = top.FullName = family
    for i, fd in enumerate(top.FDArray):
        fd.FontName = f"{family}-{i}"
    original.flavor = "woff2"
    temp = dest.with_suffix(".tmp")
    original.save(temp)
    with TTFont(temp) as check:
        if required != set(check.getBestCmap()):
            raise ValueError(f"Unexpected subset in {temp}")
    temp.replace(dest)
    print(dest.name, len(required))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    folder = parser.parse_args().source
    chars = characters()
    refresh(folder / "SourceHanSerifSC-Regular.otf", "serif", "BookSong", 400, chars)
    refresh(folder / "SourceHanSansSC-Medium.otf", "sans", "BookHei", 500, chars)
