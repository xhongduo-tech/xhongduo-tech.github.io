"""Generate the manuscript inventory from the same published sections as the reader."""
import re

from build import Site, ROOT, split_front_matter


def progress():
    site = Site(check_only=True)
    lines = ["# LLM 全书写作进度", "",
             "由 `python tools/book_progress.py` 从大纲和可发布正文生成。知识点数只统计已有对应正文锚点的条目。代码、资料和教学质量另行复核。", "",
             "| 卷 | 章节 | 正文小节 | 对应知识点 | 下一个未写小节 |",
             "|---|---:|---:|---:|---|"]
    details = []
    for v in site.volumes:
        chapters = [c for c in site.chapters if c.part.no in v["parts"]]
        sections = [s for c in chapters for s in c.sections]
        ready = [s for s in sections if s.note]
        pending = [s for s in sections if not s.note]
        complete = sum(all(s.note for s in c.sections) for c in chapters)
        first = f"{pending[0].label} {pending[0].title}" if pending else "已成文"
        lines.append(f'| {v["label"]} {v["title"]} | {complete}/{len(chapters)} | {len(ready)}/{len(sections)} | '
                     f'{sum(len(s.points) for s in ready)}/{sum(len(s.points) for s in sections)} | {first} |')
        details.extend(["", f'## {v["label"]} {v["title"]}', ""])
        for ch in chapters:
            completed = []
            for s in ch.sections:
                if not s.note:
                    continue
                link = f'../content/book/{ch.slug}/{s.index}.md'
                text = (ROOT / 'docs' / link).read_text(encoding='utf-8')
                meta, body = split_front_matter(text)
                if re.search(r"^```python\b", body, re.M) and not meta.get("ran"):
                    raise ValueError(f"{s.label} 有 Python 示例但缺少 ran 记录")
                completed.append(f'[{s.label}]({link})')
            if completed:
                details.append(f'- {ch.id} {ch.title}（{len(completed)}/{len(ch.sections)}）　' + " · ".join(completed))
    st = site.stats()
    lines += ["", f'共 {st["chapters"]} 章，{st["written"]}/{st["sections"]} 节已有正文，'
                  f'剩余 {st["sections"] - st["written"]} 节。']
    return "\n".join(lines + details) + "\n"


if __name__ == "__main__":
    (ROOT / "docs" / "BOOK_PROGRESS.md").write_text(progress(), encoding="utf-8")
