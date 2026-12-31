"""Bind the two book manuscripts to their existing worked examples by stable IDs."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "content" / "engineering"


def bind_book(topic, render):
    path = ROOT / (topic["slug"] + ".md")
    lead, *chapters = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
    title, foreword = lead.strip().split("\n", 1)
    if title != "# " + topic["title"] or len(chapters) != len(topic["groups"]):
        raise ValueError(f"{path} 书名或章节数量与目录不一致")
    topic["foreword"] = render(foreword.strip())[0]
    for group, manuscript in zip(topic["groups"], chapters):
        head, *sections = re.split(r"^### ", manuscript.strip(), flags=re.M)
        label, intro = head.split("\n", 1)
        key, name = label.split(" ", 1)
        if key != group["id"] or len(sections) != len(group["pages"]):
            raise ValueError(f"{path} {key} 章序或节数与目录不一致")
        sections[-1], review, question, solution = re.split(r"^[>?!] ", sections[-1], flags=re.M)
        if not all(x.strip() for x in (intro, review, question, solution)):
            raise ValueError(f"{path} {key} 缺章首、小结或练习")
        group.update(name=name, intro=intro.strip(), review=review.strip(),
                     question=question.strip(), solution=solution.strip(),
                     url=topic["url"] + f"chapter-{group['index']}/")
        for n, (page, block) in enumerate(zip(group["pages"], sections), 1):
            heading, body = block.strip().split("\n", 1)
            source, heading = heading.split(" ", 1)
            if source != page["id"] or not body.strip() or not page["written"]:
                raise ValueError(f"{path} {source} 与配套正文不一致")
            page.update(heading=heading, anchor=f"s-{n}", lesson=render(body.strip(), figdir=page["figdir"])[0],
                        lesson_url=group["url"] + f"#s-{n}", lesson_text=re.sub(r"\{\{fig:[^|]+\|(.+?)\}\}", r"\1", body.strip()))
