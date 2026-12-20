"""复核全书连续阅读、来源、练习和代码配对。仅检查文本，示例执行交给 verify_notes。"""
import re
from pathlib import Path

from build import ROOT, split_front_matter
from curriculum import load_parts
from verify_notes import BLOCK


ARTIFACT = re.compile(r"(?:NaN|undefined|null)?\d+-\d+/\d+\.md\b")


def audit():
    parts = load_parts(ROOT / "content/curriculum")
    chapters = [c for part in parts for c in part.chapters]
    sections = [s for c in chapters for s in c.sections]
    expected = {Path(s.chapter.slug, f"{s.index}.md") for s in sections}
    book = ROOT / "content/book"
    files = {p.relative_to(book) for p in book.glob("*/*.md")}
    errors = []
    for p in sorted(files ^ expected):
        errors.append(f"{p} 正文与目录不对应")
    for ch in chapters:
        if not all((ch.verified, ch.lab, ch.goal, ch.src)):
            errors.append(f"{ch.id} 缺少核对日期、实验、目标或来源")
    count = answers = notes = 0
    note_sources = {}
    for i, sec in enumerate(sections):
        p = book / sec.chapter.slug / f"{sec.index}.md"
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8")
        meta, body = split_front_matter(raw)
        if meta.get("draft") or not all(meta.get(k) for k in ("prereq", "summary")):
            errors.append(f"{sec.label} 未发布或缺少导读")
        if sec.index == 1 and not meta.get("chapter_opening"):
            errors.append(f"{sec.label} 缺章首引言")
        blocks = list(BLOCK.finditer(body))
        for k, block in enumerate(blocks):
            if block["lang"] != "python":
                continue
            count += 1
            output = blocks[k+1] if k+1 < len(blocks) else None
            if not meta.get("ran") or not output or output["lang"] != "output" or body[block.end():output.start()].strip():
                errors.append(f"{sec.label} 示例缺少环境或紧随的输出")
        article = BLOCK.sub("", body)
        study = p.with_suffix(".study")
        texts = [("正文", article), ("导读", str(meta))]
        if study.is_file():
            texts.append(("图解与练习", study.read_text(encoding="utf-8")))
        for field, text in texts:
            if fragment := ARTIFACT.search(text):
                errors.append(f"{sec.label} {field}含书稿文件名残留 {fragment.group()!r}")
        definitions = re.findall(r"^\[\^([\w-]+)\]:[ \t]*(.*)$", article, re.M)
        refs = re.findall(r"\[\^([\w-]+)\](?!:)", article)
        if not definitions or len(definitions) != len(dict(definitions)) or set(refs) != set(dict(definitions)):
            errors.append(f"{sec.label} 脚注缺失、重复定义或引注不匹配")
        elif list(dict.fromkeys(refs)) != [key for key, _ in definitions]:
            errors.append(f"{sec.label} 请按正文首次引用顺序排列脚注定义，确保各版本编号一致")
        for key, content in definitions:
            notes += 1
            text = content.strip()
            if not text:
                errors.append(f"{sec.label} 脚注 {key} 缺少内容")
            if text in note_sources:
                errors.append(f"{sec.label} 脚注 {key} 与 {note_sources[text]} 重复")
            note_sources[text] = sec.label
        solutions = re.findall(r'<details class="ans"[^>]*>\s*<summary>[^<]+</summary>\s*(.*?)</details>', article, re.S)
        if not solutions or any(not s.strip() for s in solutions):
            errors.append(f"{sec.label} 缺少练习反馈")
        answers += len(solutions)
        if i + 1 < len(sections):
            address = f"/book/{sections[i+1].slug}/"
            if address not in article:
                errors.append(f"{sec.label} 没有指向下一节的链接 {address}")
    print(f"{len(chapters)} 章，{len(sections)} 节，{count} 段 Python，{answers} 组练习反馈，{notes} 条脚注")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    audit()
