#!/usr/bin/env python3
"""专题研究页面体检：front matter、篇幅、插图、交互组件、代码块 output、站内链接与占位痕迹。

    python tools/check_research.py                       # 检查全部专题
    python tools/check_research.py content/projects/topics/llm-inference
    python tools/check_research.py --quiet               # 只打印错误与汇总

退出码：0 = 没有错误；1 = 有错误（警告不影响退出码）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "content" / "projects" / "topics"

WIDGETS = {"kvcache", "roofline", "specdec"}
PLACEHOLDERS = ("TODO", "FIXME", "待补充", "待写", "占位页", "（占位）")
FRONT_KEYS = ("title", "summary", "src", "verified", "updated")
MIN_WORDS = 2000        # 正文篇幅下限（与站点 count_words 同口径：汉字数 + 英文/数字词数）
MAX_WORDS = 9000        # 上限，高于它怀疑注水（警告）
MIN_FIGS = 2            # 每页插图下限（警告）
MAX_TABLE_COLS = 5


def parse_front_matter(text: str):
    """返回 (front matter 字典, 正文)。没有 front matter 时返回 (None, 全文)。"""
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end < 0:
        return None, text
    raw, body = text[3:end], text[end + 4:]
    try:
        import yaml
        data = yaml.safe_load(raw) or {}
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
        for line in raw.splitlines():
            m = re.match(r"^([A-Za-z_][\w-]*):\s*(.+)$", line)
            if m:
                data[m.group(1)] = m.group(2).strip().strip('"')
    return data, body


def load_topics() -> dict:
    """{slug: {page_id: {"title": ..., "group": ...}}}"""
    topics: dict = {}
    for yml in sorted(TOPICS.glob("*/topic.yml")):
        try:
            import yaml
            data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            print(f"✗ {yml.relative_to(ROOT)}: topic.yml 解析失败：{exc}")
            continue
        pages: dict = {}
        for group in data.get("groups") or []:
            for page in group.get("pages") or []:
                pages[page["id"]] = {"title": page.get("title", ""), "group": group.get("id", "")}
        topics[data.get("slug") or yml.parent.name] = pages
    return topics


def check_page(path: Path, pages: dict, all_pages: dict, figs_dir: Path):
    errs: list[str] = []
    warns: list[str] = []
    text = path.read_text(encoding="utf-8")
    fm, body = parse_front_matter(text)
    if fm is None:
        return ["缺少 front matter（文件要以 --- 开头）"], []

    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]|\t(?:ext\{|imes\b)", body):
        errs.append("正文中有异常控制字符，请检查公式中的反斜杠转义")

    for key in FRONT_KEYS:
        if not fm.get(key):
            errs.append(f"front matter 缺字段 {key}")

    if "{{base}}" in str(fm.get("src", "")):
        errs.append("src 里不要写 {{base}}（模板不会替换它，会渲染成死链）；站内页面用 see_also 或正文链接")

    pid = path.stem
    if pid not in pages:
        errs.append("页面 id 不在 topic.yml 里（会成为孤儿页）")
    else:
        want, got = pages[pid]["title"], str(fm.get("title", "")).strip()
        if want and got and want != got:
            warns.append(f"标题与 topic.yml 不一致：{got} ≠ {want}")

    words = len(re.findall("[一-鿿]", body)) + len(re.findall("[A-Za-z0-9_]+", body))
    if words < MIN_WORDS:
        warns.append(f"篇幅偏短：正文 {words} 字（建议 ≥ {MIN_WORDS}）")
    elif words > MAX_WORDS:
        warns.append(f"篇幅偏长：正文 {words} 字（建议 ≤ {MAX_WORDS}，检查是否注水）")

    figs = re.findall(r"\{\{fig:([^}|]+)", body)
    for name in figs:
        if not (figs_dir / f"{name.strip()}.svg").exists():
            errs.append(f"插图缺失：figs/{name.strip()}.svg")
    if len(figs) < MIN_FIGS:
        warns.append(f"插图偏少：{len(figs)} 张（建议 ≥ {MIN_FIGS}）")
    for name in re.findall(r"\{\{rwidget:([^}|]+)", body):
        if name.strip() not in WIDGETS:
            errs.append(f"未知交互组件：{name.strip()}（可用：{', '.join(sorted(WIDGETS))}）")

    for line_no, line in enumerate(body.splitlines(), 1):
        s = line.strip()
        if (s.startswith("{{fig:") or s.startswith("{{rwidget:")) and not s.endswith("}}"):
            warns.append(f"第 {line_no} 行：宏没有独占一行")

    for topic, page in re.findall(r"\{\{base\}\}/project/([\w-]+)/([\w-]+)/", body):
        if topic not in all_pages:
            errs.append(f"站内链接指向未知专题：{topic}")
        elif page not in all_pages[topic]:
            errs.append(f"站内链接指向不存在的页面：{topic}/{page}")

    for ref in fm.get("see_also") or []:
        if "/" not in str(ref):
            errs.append(f"see_also 写法应为 专题/页面 id：{ref}")
            continue
        topic, page = str(ref).split("/", 1)
        if topic not in all_pages or page not in all_pages[topic]:
            errs.append(f"see_also 指向不存在的页面：{ref}")

    for word in PLACEHOLDERS:
        if word in body:
            errs.append(f"正文里还留着占位痕迹：{word}")

    lines = body.splitlines()
    in_fence, fence_lang, fence_start, in_admonition, has_python = False, "", 0, False, False
    for i, line in enumerate(lines):
        s = line.strip()
        if line.startswith("!!! "):
            in_admonition = True
            continue
        if in_admonition and s and not line.startswith((" ", "\t")):
            in_admonition = False
        if not s.startswith("```"):
            continue
        if not in_fence:
            in_fence, fence_lang, fence_start = True, s[3:].strip(), i
            if in_admonition:
                warns.append(f"第 {i + 1} 行：提示框里出现了代码块")
        else:
            in_fence = False
            if fence_lang in ("python", "py"):
                has_python = True
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j >= len(lines) or lines[j].strip() != "```output":
                    errs.append(f"第 {fence_start + 1} 行的 python 代码块后面没有紧跟 ```output")
                else:
                    k = j + 1
                    while k < len(lines) and not lines[k].startswith("```"):
                        k += 1
                    if k == j + 1:
                        errs.append(f"第 {j + 1} 行的 ```output 是空的（先放空块，再跑 verify_notes.py --write）")
    if has_python and not fm.get("ran"):
        errs.append("页面有 python 代码块，但 front matter 缺 ran")

    widest = max((line.count("|") - 1 for line in lines
                  if line.startswith("|") and line.rstrip().endswith("|")), default=0)
    if widest > MAX_TABLE_COLS:
        warns.append(f"表格最宽 {widest} 列（建议 ≤ {MAX_TABLE_COLS}）")

    return errs, warns


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    targets = [a for a in argv if not a.startswith("--")]
    topics = load_topics()
    dirs = [Path(t) for t in targets] or [p.parent for p in sorted(TOPICS.glob("*/topic.yml"))]
    total_err = total_warn = total_pages = 0
    for d in dirs:
        d = d if d.is_absolute() else ROOT / d
        slug = d.name
        if not (d / "topic.yml").exists():
            print(f"✗ {d}: 没有 topic.yml")
            total_err += 1
            continue
        pages = topics.get(slug, {})
        figs_dir = d / "figs"
        written = set()
        for md in sorted(d.glob("*.md")):
            written.add(md.stem)
            errs, warns = check_page(md, pages, topics, figs_dir)
            total_pages += 1
            total_err += len(errs)
            total_warn += len(warns)
            if errs or (warns and not quiet):
                print(f"\n{md.relative_to(ROOT)}")
                for e in errs:
                    print(f"  ✗ {e}")
                if not quiet:
                    for w in warns:
                        print(f"  ! {w}")
        missing = [pid for pid in pages if pid not in written]
        if missing:
            print(f"\n{slug}: 尚未写出 {len(missing)}/{len(pages)} 页 → {', '.join(missing)}")
    print(f"\n共检查 {total_pages} 页：{total_err} 个错误，{total_warn} 个警告")
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
