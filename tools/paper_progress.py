"""从全书引用和独立精读稿生成分卷覆盖情况。"""

from urllib.parse import quote

from build import ROOT, Site
from papers import source_index


def report():
    site = Site()
    guides = {g['source_id']: g for g in site.guides}
    sources = source_index(site.chapters, [])
    chapters = {ch.id: ch for ch in site.chapters}
    notes = sum(len(g["notes"]) for g in guides.values())
    core = sum(g["level"] == "核心" for g in guides.values())
    withdrawn = {s['id'] for s in site.paper_sources if s.get('withdrawal')}
    full_count = sum(bool(g.get('scope')) for g in guides.values())
    self_count = sum(bool(s.get('reading')) for s in site.paper_sources)
    covered = {s["id"] for s in site.paper_sources if s.get("guide")}
    pending = [s for s in sources if s['id'] not in covered and s['id'] not in withdrawn]
    pending.sort(key=lambda s: -len(s['chapters']))
    root = site.cfg['url'] + site.base
    lines = [
        "# 论文精读覆盖情况", "",
        f"[进入精读目录]({root}/article/)　核心 {core} 篇，拓展 {len(site.library)-core} 篇，共 {len(site.library):,} 篇，附 {len(site.library):,} 组自测。",
        "",
        f"全书各章的资料区有 {len(sources):,} 条可按来源标识合并的 arXiv、ACL Anthology 和 PMLR 记录。"
        f"加入精读稿后共 {len(site.paper_sources):,} 条，其中 {len(pending):,} 条可读来源尚未关联精读，{len(withdrawn)} 条已撤回。"
        "不同出版版本可能分别计数，其他来源和只在正文出现的链接未计入。引用章数只能说明在本书中的复用程度。",
        "", f"[逐段精读]({root}/article/?depth=full) {full_count} 篇，选段精读 {len(guides)-full_count} 篇，合计 {notes:,} 条原文批注。"
        f"[专题精读]({root}/article/?depth={quote('专题')}) {len(site.reviews)} 篇，共 {sum(len(g['sections']) for g in site.reviews):,} 处页码对照。"
        f"另有 {self_count} 个原文自读页，包含已配精读的对读来源。自读页和精读稿有重叠，逐页笔记不计入批注数。",
        "", "## 各卷引用", "",
        "一篇论文在同一卷内只计一次，跨卷引用分别计入各卷。按原始引用统计，精读稿另列的推荐章节不参与计数。",
        "", "| 卷 | 来源记录 | 有精读 | 未关联（含撤回） |", "|---|---:|---:|---:|",
    ]
    for vol in site.volumes:
        cited = [s for s in sources if any(chapters[c].part.volume['id']==vol['id'] for c in s['chapters'])]
        n = sum(s["id"] in covered for s in cited)
        lines.append(f"| {vol['label']} {vol['title']} | {len(cited)} | {n} | {len(cited)-n} |")
    lines.extend(["", "## 逐段稿与选段稿", "",
                  "逐段稿列明正文、附录与图表范围，附有可运行算例和延伸文献。其余稿件讲解选段。核心篇均附有教学实验，实验用于复核关键计算或假设。",
                  "", "| 论文 | 批注数 | 逐段精读范围 |", "|---|---:|---|"])
    for g in guides.values():
        if g.get('scope'):
            lines.append(f"| [{g['name']}]({root}/article/{g['slug']}/) | {len(g['notes'])} | {g['scope']} |")
    lines.extend(["", "## 来源阅读优先级", "",
                  "优先指主线方法、基础文献和关键验证，进阶指重要变体或对照，专题供具体任务查阅。按书内学习依赖划分，不代表论文引用排名。",
                  "", "| 阅读次序 | 逐段精读 | 选段精读 | 专题精读 | 未关联（含撤回） |", "|---|---:|---:|---:|---:|"])
    for level in ('优先', '进阶', '专题'):
        items = [s for s in site.paper_sources if s['priority']==level]
        full = sum(s.get('depth') == '逐段' for s in items)
        selected = sum(s.get('depth') == '选段' for s in items)
        review = sum(s.get('depth') == '专题' for s in items)
        lines.append(f"| {level} | {full} | {selected} | {review} | {len(items)-full-selected-review} |")
    studies = [s for s in site.paper_sources if s.get('study')]
    groups = {s['study']['group'] for s in studies}
    primers = {s['study']['primer'] for s in studies}
    lines.extend(["", "## 按问题对读", "",
                  f"[{len(studies)} 条来源]({root}/article/?study=all#sources)分为 {len(groups)} 组，共用 {len(primers)} 篇前置精读。"
                  "先读每组的前置篇，再带着同一问题查原文。分组和导读问题不计入批注数。",
                  f"[只看已配精读的对读来源]({root}/article/?study=all&status=yes#sources)",
                  "", "| 对读任务 | 组数 | 来源 | 已配精读 |", "|---|---:|---:|---:|"])
    for kind in dict.fromkeys(s['study']['kind'] for s in studies):
        items = [s for s in studies if s['study']['kind'] == kind]
        count = len({s['study']['group'] for s in items})
        n = sum(bool(s.get('guide')) for s in items)
        lines.append(f"| [{kind}]({root}/article/?study={quote(kind)}#sources) | {count} | {len(items)} | {n} |")
    lines.extend(["", "## 阅读顺序", "", "| 专题 | 层次 | 精读与原文 | 批注数 |", "|---|---|---|---:|"])
    for g in guides.values():
        version = "ACL" if g["acl"] else "PMLR" if g.get("proceedings") else f"v{g['version']}"
        lines.append(f"| {g['track']} | {g['level']} | [{g['name']}]({root}/article/{g['slug']}/) · "
                     f"[{version}]({g['source']}) | {len(g['notes'])} |")
    lines.extend(["", "## 专题精读原文对照", "",
                  "页码从固定版本 PDF 的第一页起算。同页可以同时支持方法和边界判断。", "",
                  "| 方向 | 阅读问题 | 方法 | 证据 | 边界 |", "|---|---|---:|---:|---:|"])
    for g in sorted(site.reviews, key=lambda r: (r['track'], r['slug'])):
        link = f"{root}/article/{g['slug']}/"
        pages = ' | '.join(f"[{s['page']}]({link}#page={s['page']})" for s in g['sections'])
        lines.append(f"| {g['track']} | [{g['question']}]({link}) | {pages} |")
    if not any(len(s['chapters']) >= 3 for s in pending):
        lines.extend(["", "## 跨章引用", "",
                      "资料区至少三章引用的索引条目均已有精读。"
                      f"其余条目可在[来源索引]({root}/article/#sources)中筛选查看。", ""])
        return '\n'.join(lines)
    lines.extend(["", "## 仍待核查的跨章引用", "",
                  "按引用章数列出至少三章使用、尚未关联精读的条目。书内简称可能与正式题名不同。"
                  f"其他条目见[来源索引]({root}/article/#sources)。", "",
                  "| 原文 | 引用章数 | 章号 |", "|---|---:|---|"])
    for s in pending:
        if len(s['chapters']) < 3:
            break
        name = s['labels'][0].replace('|', '｜')
        lines.append(f"| [{name}]({s['url']}) | {len(s['chapters'])} | {', '.join(s['chapters'])} |")
    return '\n'.join(lines)+'\n'


if __name__ == "__main__":
    (ROOT / "docs/PAPER_PROGRESS.md").write_text(report(), encoding='utf-8')
