"""固定版本的精读稿与全书中链接的论文索引。ACL 出版物按许可保留，浏览器从 arXiv 与 PMLR 加载其他原文。"""
import json
import re
from pathlib import Path
from urllib.parse import urlparse
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARXIV = re.compile(r'https?://(?:www\.)?arxiv\.org/(?:abs|html|pdf)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?')
# 已对照作者与题名的会议版本。索引保留会议链接，批注仅对应标定的 arXiv 版本。
EDITIONS = {
    'https://aclanthology.org/2026.emnlp-main.1885': '2606.02388',
    'https://aclanthology.org/D19-1410': '1908.10084',
    'https://aclanthology.org/P16-1162': '1508.07909',
    'https://aclanthology.org/P18-1031': '1801.06146',
    'https://aclanthology.org/N18-1202': '1802.05365',
    'https://aclanthology.org/N19-1423': '1810.04805',
}
TRACKS = ('基础方法', '模型架构', '预训练', '对齐与推理', '系统工程', '检索与应用', '多模态', '评测与安全')


def key_annotations(g, overview):
    """Editorial summaries cite stable note IDs. Other guides use a short, reproducible route."""
    notes = g['notes']
    positions = {n['id']: i for i, n in enumerate(notes)}
    if overview:
        # Split after each claim so that every marker has its own source link.
        segments = re.split(r'\[(\d+)\]', overview)
        ids = [int(pin) for pin in segments[1::2]]
        if (not ids or not set(ids) <= positions.keys()
                or any('[' in s or ']' in s for s in segments[::2])):
            raise ValueError(f"{g['slug']} 导读的原文锚点有误")
        g['overview'] = [(s, positions[int(segments[i*2+1])] if i < len(ids) else None)
                         for i, s in enumerate(segments[::2])]
        # Keep the derivation shortcut inside the compact reading route.
        selected = {positions[pin] for pin in ids} | {g['focus_index']}
    else:
        # The worked derivation is a human-selected anchor in every guide. Do not
        # fabricate a result or a caveat for papers that have no matching note.
        selected = {g['focus_index']}
        for kinds in [('问题','概念'), ('实验',), ('边界',), ('方法','图解','公式'), ('图解','概念','方法')]:
            if len(selected) == 5:
                break
            available = [i for i,n in enumerate(notes) if n['kind'] in kinds and i not in selected]
            if not available:
                continue
            def priority(i):
                n = notes[i]
                # Prefer an explicit figure/table for evidence and avoid appendix
                # boilerplate. Use source order as a final, stable tie-break.
                ref = n['ref']
                return ('附录' in ref or '参考文献' in ref or '致谢' in ref,
                        kinds.index(n['kind']),
                        n['kind'] == '实验' and not re.search(r'[图表]\s*\d', ref),
                        n['page'] in {notes[j]['page'] for j in selected}, i)
            selected.add(min(available, key=priority))
    g['landmarks'] = sorted(selected)
    for i, n in enumerate(notes):
        n['key'] = i in selected
        # A schematic explanation is not necessarily attached to a figure.
        ref = re.search(r'(图|表)\s*([A-Z]?\d+(?:\.\d+)?)', n['ref'])
        if ref:
            n['caption'] = ('figure' if ref[1] == '图' else 'table') + ':' + ref[2]


def load_guides(chapters):
    highlights = yaml.safe_load((ROOT / 'content/paper-highlights.yml').read_text(encoding='utf-8'))
    ids = {ch.id for ch in chapters}
    guides = []
    for path in sorted((ROOT / 'content/papers').glob('*.yml')):
        g = yaml.safe_load(path.read_text(encoding='utf-8'))
        key = path.stem
        def require(ok, msg):
            if not ok:
                raise ValueError(f'{path.name} {msg}')
        require(all(isinstance(k, str) and k.isidentifier() for k in g), '请检查字段名是否含多余的标点或空格')
        acl = (ROOT / "static/acl" / (key + ".pdf")).is_file()
        proceedings = g.get("proceedings")
        if proceedings is not None:
            require(not acl and re.fullmatch(r'[a-z]+[0-9]{2}[a-z]+', key)
                    and isinstance(proceedings, str)
                    and re.fullmatch(r'https://proceedings\.mlr\.press/v[0-9]+/' + key, proceedings),
                    'PMLR 论文编号与会议来源不符')
        else:
            require(acl or re.fullmatch(r'\d{4}\.\d{4,5}', key), '需要 arXiv 编号或已授权的 ACL 出版物')
        for k in 'year order pages version'.split():
            require(type(g.get(k)) is int and g[k] > 0, k)
        for k in 'title name authors question intro quiz answer primer diagram derive focus bridge related'.split():
            require(isinstance(g.get(k),str) and g[k].strip(), k)
            require(g[k].count('$') % 2 == 0, f'{k} 公式定界符不成对')
        require('$' in g['derive'], '缺少推导')
        steps = [part.split('~') for part in g['diagram'].split('|')]
        require(3 <= len(steps) <= 5 and all(len(step) == 2 and all(x.strip() for x in step)
                                              for step in steps), '图解需要三至五个带说明的步骤')
        g['steps'] = steps
        require(re.fullmatch(r'[0-9a-f]{64}', g['sha256']), '原文校验值有误')
        require(g.get('level') in ('核心','拓展') and g.get('track') in TRACKS, '分类有误')
        require(g['chapters'] and set(g['chapters']) <= ids, '章节有误')
        require(len(g.get('notes',[])) >= 5, '批注缺少完整阅读路径')
        headings = [n['heading'] for n in g['notes']]
        require(headings.count(g['focus']) == 1, '推导必须绑定唯一批注')
        g['focus_index'] = headings.index(g['focus'])
        pins = [n.get('id') for n in g['notes']]
        require(all(type(pin) is int and pin > 0 for pin in pins) and len(set(pins)) == len(pins),
                '每条批注都需要固定且唯一的正整数 id')
        if g.get('scope'):
            require(g.get('implementation') and g.get('experiment') and g.get('sources_extra'), '逐段稿需配验证说明、代码与延伸来源')
        if g.get('experiment'):
            require(g.get('implementation') and g['experiment'].count('$') % 2 == 0, '算例或公式不完整')
        if g.get('implementation'):
            compile(g['implementation'], str(path), 'exec')
        for source in g.get('sources_extra', []):
            require(source['title'].strip() and source['url'].startswith('https://'), '延伸文献链接不正确')
        last = 0
        for n in g['notes']:
            require(n.get('kind') in ('问题', '概念', '方法', '公式', '图解', '实验', '边界'), '批注类型有误')
            require(n['text'].count('$') % 2 == 0, '公式定界符不成对')
            require(type(n['page']) is int and last <= n['page'] <= g['pages'] and n['page'] >= 1, '页码或顺序有误')
            last = n['page']
            x, y, w, h = n['box']
            require(min(x,y) >= 0 and min(w,h)>0 and x+w <= 100 and y+h <= 100, '批注越界')
            require(all(isinstance(n.get(k),str) and n[k].strip() for k in ['ref','kind','heading','text']), '缺少标注信息')
        g.update(slug=key, acl=acl)
        if acl:
            from hashlib import sha256
            source = "https://aclanthology.org/" + key
            require(sha256((ROOT/"static/acl"/(key+".pdf")).read_bytes()).hexdigest() == g["sha256"], "会议版校验失败")
            g.update(source=source, pdf=source+".pdf", source_id=source,
                     license="by/4.0" if g["year"] >= 2016 else "by-nc-sa/3.0")
        elif proceedings:
            g.update(source_id=proceedings, source=proceedings+".html",
                     pdf=proceedings+"/"+key+".pdf")
        else:
            g.update(source_id=key, pdf=f"https://arxiv.org/pdf/{key}v{g['version']}",
                     source=f"https://arxiv.org/abs/{key}v{g['version']}")
        key_annotations(g, highlights.pop(key, None))
        guides.append(g)
    if highlights:
        raise ValueError(f'找不到导读对应的精读稿 {list(highlights)}')
    slugs = {guide['slug'] for guide in guides}
    for guide in guides:
        if guide['related'] == guide['slug'] or guide['related'] not in slugs:
            raise ValueError(f"{guide['slug']} 对读链接无效 {guide['related']}")
    return sorted(guides, key=lambda g:(g['order'],g['slug']))


def source_index(chapters, guides):
    """按论文标识去重。保留原链接标签与引用章号，避免把书内简称错当作正式论文题名。"""
    seen = {}
    for ch in chapters:
        for link in ch.sources:
            url = link.get('url','')
            m = ARXIV.match(url)
            if m:
                key = m[1]
            elif urlparse(url).hostname in {'aclanthology.org','proceedings.mlr.press'}:
                key = re.sub(r'\.(?:pdf|html)$','',url.split('#')[0].rstrip('/'))
            else:
                continue
            key = EDITIONS.get(key, key)
            item = seen.setdefault(key, dict(id=key, url=url, labels=[], chapters=[]))
            if urlparse(url).hostname == 'aclanthology.org' and key in EDITIONS.values():
                item['edition'] = url
            if m:
                item['url'] = url
            elif item.get('edition') and item['url']==url:
                item['url'] = 'https://arxiv.org/abs/' + key
            if link['text'] not in item['labels']:
                item['labels'].append(link['text'])
            if ch.id not in item['chapters']:
                item['chapters'].append(ch.id)
    for g in guides:
        key = g['source_id']
        item = seen.setdefault(key,dict(id=key, url=g['source'], labels=[], chapters=g['chapters']))
        item['url'] = g['source'] + ('/' if g['acl'] else '')
        item['first_author'] = g['authors']
        if 'edition' in item:
            g['edition'] = item['edition']
        item['guide'] = g['name']
        if g['slug'] != key:
            item['slug'] = g['slug']
        item['chapters'] = sorted(set(item['chapters'] + g['chapters']),
                                  key=lambda ch: tuple(map(int,ch.split('.'))))
        item['title'] = g['title']
        item['depth'] = '逐段' if g.get('scope') else '选段'
        item['topic'] = g['track']
        item['priority'] = '优先' if g['level']=='核心' else '进阶'
    if guides:
        tagged = set()
        catalog = yaml.safe_load((ROOT / 'content/source-topics.yml').read_text(encoding='utf-8'))
        for group in catalog:
            for tier in ('优先', '进阶', '专题'):
                for key in group.get(tier, []):
                    if key in tagged or key not in seen:
                        raise ValueError(f'来源分组重复或失效 {key}')
                    tagged.add(key)
                    seen[key].update(topic=group['topic'], priority=tier, prompt=group['question'])
        titles = json.loads((ROOT / 'content/source-titles.json').read_text(encoding='utf-8'))
        for item in seen.values():
            # Preserve the searchable full author name when the byline uses a short form.
            if item.get('guide') and item['id'] in titles:
                item['first_author'] = titles[item['id']]['first_author'] or item['first_author']
            if not item.get('guide'):
                record = titles[item['id']]
                if not record['title'].strip() or not record['first_author'].strip():
                    raise ValueError(f"缺少题名或第一作者 {item['id']}")
                item.update(record)
            if titles.get(item['id'], {}).get('withdrawal') and item.get('guide'):
                raise ValueError(f"已撤回来源不可列入精读 {item['id']}")
            if 'priority' not in item:
                raise ValueError(f"新来源尚未分组 {item['id']}")
        add_reading_tasks(seen, guides)
        add_source_pages(seen, guides)
    return list(seen.values())


def add_source_pages(seen, guides):
    """页码取自固定 PDF 的物理页序，独立于精读稿和人工批注统计。"""
    records = json.loads((ROOT / 'content/source-pages.json').read_text(encoding='utf-8'))
    originals = {g['source_id']: g for g in guides}
    slugs = set()
    for key, record in records.items():
        if key not in seen:
            raise ValueError(f'原文页码找不到来源 {key}')
        if seen[key].get('withdrawal'):
            raise ValueError(f'已撤回来源不可列入原文定位 {key}')
        url = record['pdf']
        if key.startswith('https://aclanthology.org/'):
            valid = url == key + '.pdf'
        elif key.startswith('https://proceedings.mlr.press/'):
            valid = url == key + '/' + key.rsplit('/', 1)[1] + '.pdf'
        else:
            valid = re.fullmatch(re.escape('https://arxiv.org/pdf/' + key) + r'v[1-9]\d*', url)
        pages = record['pages']
        if not valid or type(pages) is not int or pages < 1 or not re.fullmatch(r'[0-9a-f]{64}', record['sha256']):
            raise ValueError(f'原文版本或页数有误 {key}')
        if any(not label.strip() or type(p) is not int or not 1 <= p <= pages
               for label, p in record['marks'].items()):
            raise ValueError(f'原文页码越界 {key}')
        guide = originals.get(key)
        if guide and (guide['sha256'] != record['sha256'] or guide['pages'] != pages):
            raise ValueError(f'精读与页码索引需使用同一原文 {key}')
        slug = key.rsplit('/', 1)[-1]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', slug) or slug in slugs:
            raise ValueError(f'原文自读地址无效或重复 {key}')
        slugs.add(slug)
        if key.startswith('https://aclanthology.org/'):
            from hashlib import sha256
            data = (ROOT / 'static/acl' / (slug + '.pdf')).read_bytes()
            if sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'ACL 自读原文摘要不匹配 {key}')
        seen[key]['reading'] = dict(record, slug=slug)


def add_reading_tasks(seen, guides):
    """Keep comparisons intact when a candidate receives its own guide."""
    primers = {g['slug']: g['name'] for g in guides}
    tasks = yaml.safe_load((ROOT / 'content/source-tasks.yml').read_text(encoding='utf-8'))
    for task in tasks:
        papers, primer = task['papers'], task['primer']
        if not papers or primer not in primers or not task['task'].strip() or not task['kind'].strip():
            raise ValueError(f'对读任务不完整 {task}')
        for key in papers:
            if key not in seen or 'study' in seen[key] or seen[key].get('slug', key) == primer:
                raise ValueError(f'来源重复、失效或与前置精读相同 {key}')
            seen[key]['study'] = dict(group=papers[0], size=len(papers), kind=task['kind'],
                                      question=task['task'], primer=primer, name=primers[primer])
    missing = [key for key, item in seen.items() if not item.get('guide') and 'study' not in item]
    if missing:
        raise ValueError(f'未编排阅读任务的来源 {missing}')
