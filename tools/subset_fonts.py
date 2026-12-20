"""Optional maintenance: python tools/subset_fonts.py /path/to/ttf/directory (fonttools[woff])."""
import re
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]


def headings():
    yield (ROOT / "site.yml").read_text(encoding="utf-8")
    for template in (ROOT / "templates").glob("*.html"):
        yield template.read_text(encoding="utf-8")
    for file in (ROOT / "content").rglob("*.md"):
        if "drafts" in file.parts:
            continue
        for line in file.read_text(encoding="utf-8").splitlines():
            if re.match(r"^(?:#+ |title:)", line):
                yield line


def print_characters():
    # GitHub's Linux runner lacks CJK fonts. Include common simplified characters
    # for future chapters, plus every non-ASCII character in the current book.
    chars = set()
    for high in range(0xa1, 0xf8):
        for low in range(0xa1, 0xff):
            chars.update(bytes((high, low)).decode("gb2312", errors="ignore"))
    for directory in ("content", "templates", "static/css", "static/js"):
        for file in (ROOT / directory).rglob("*"):
            if file.suffix in {".study", ".md", ".svg", ".html", ".css", ".js"}:
                chars.update(file.read_text(encoding="utf-8"))
    return "".join(sorted(c for c in chars if ord(c) > 127))


def build(path, name, text, axes):
    font = TTFont(path, recalcTimestamp=False)
    options = subset.Options()
    options.layout_features = ["kern", "liga", "tnum", "locl"]
    selector = subset.Subsetter(options=options)
    selector.populate(text=text)
    selector.subset(font)
    instantiateVariableFont(font, axes, inplace=True)
    font.flavor = "woff2"
    font.save(ROOT / "static" / "fonts" / (name + ".woff2"))


if __name__ == "__main__":
    source = Path(sys.argv[1])
    latin = "".join(map(chr, range(32, 256))) + "“”‘’–—…→←×÷"
    build(next(source.glob("*Inter*.ttf")), "inter", latin, {"opsz": 16})
    build(next(source.glob("*NotoSerifSC*.ttf")), "notoserifsc", latin + "".join(headings()), {"wght": 700})
    build(next(source.glob("*NotoSerifSC*.ttf")), "print-cjk", print_characters(), {"wght": 400})
