(() => {
  const $ = id => document.getElementById(id);
  const base = document.body.dataset.base;
  const url = new URL(location.href);
  const group = url.searchParams.get('group');
  $('study-group').hidden = !group;
  $('source-intro').hidden = Boolean(group);
  $('study').hidden = Boolean(group);
  $('study').value = url.searchParams.get('study') || '';
  const guideFilters = ['track','depth','level','guide-q'];
  for (const id of guideFilters) {
    const param = url.searchParams.get(id);
    if (param) $(id).value = id === 'depth' && param === 'full' ? '逐段' : param;
    if ($(id).selectedIndex === -1) $(id).selectedIndex = 0;
  }
  if (url.searchParams.get('queue') === 'priority') $('priority').value = '优先';
  // 原来的待读条目现均已配套专题精读，保留旧收藏链接。
  if (url.searchParams.get('status') === 'no') url.searchParams.set('status', '专题');
  function syncFilter() {
    for (const key of ['study', 'topic', 'source-q']) {
      if ($(key).value) url.searchParams.set(key, $(key).value);
      else url.searchParams.delete(key);
    }
    if ($('priority').value) url.searchParams.set('queue',$('priority').value === '优先' ? 'priority' : $('priority').value);
    else url.searchParams.delete('queue');
    if ($('guide-status').value) url.searchParams.set('status',$('guide-status').value);
    else url.searchParams.delete('status');
    url.hash = location.hash;
    history.replaceState(null,'',url);
  }
  const stageNav = document.querySelector('.path-stages');
  const stages = [...stageNav.querySelectorAll('a')];
  const sections = stages.map(link => $(link.hash.slice(1)));
  function highlightStage() {
    if ($('paths').hidden || $('my-path').hidden) return;
    const edge = stageNav.getBoundingClientRect().bottom + 32;
    const current = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2
      ? sections.length - 1
      : sections.reduce((index, section, i) => section.getBoundingClientRect().top <= edge ? i : index, 0);
    if (stages[current].hasAttribute('aria-current')) return;
    stages.forEach((link,i) => {
      if (i === current) link.setAttribute('aria-current','step');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll',highlightStage,{passive:true});
  window.addEventListener('resize',highlightStage);
  // The old topic anchors are still used by the book and the reader.
  function openRoute() {
    if ($('paths').hidden) return;
    const target = $(location.hash.slice(1));
    const selected = target?.closest('.route-map');
    $('my-path').hidden = Boolean(selected);
    for (const node of document.querySelectorAll('.route-map')) node.hidden = node !== selected;
    if (!selected) {
      if (target?.closest('#my-path')) target.scrollIntoView({block:'start',behavior:'instant'});
      else if (history.state?.readingPath?.route !== 'my-path') {
        window.scrollTo({top:0,behavior:'instant'});
        $('my-title').focus({preventScroll:true});
      }
      highlightStage();
      return;
    }
    if (history.state?.readingPath?.route === selected.id) {
      selected.querySelector('details').open = history.state.readingPath.answer;
      return;
    }
    if (target?.classList.contains('route-practice')) {
      target.querySelector('details').open = true;
      target.scrollIntoView({block:'start',behavior:'instant'});
    } else {
      window.scrollTo({top:0,behavior:'instant'});
      selected.querySelector('h2').focus({preventScroll:true});
    }
  }
  $('paths').addEventListener('click', event => {
    const link = event.target.closest('a[href]');
    const node = link?.closest('.route-map, #my-path');
    if (!node || link.hash || event.defaultPrevented || event.button || event.ctrlKey || event.shiftKey ||
        event.metaKey || event.altKey || link.target) return;
    const readingPath = {
      route: node.id, answer: node.querySelector('.route-practice details')?.open,
      link: link.getAttribute('href'), y: link.getBoundingClientRect().top, width: innerWidth
    };
    try { history.replaceState({...history.state,readingPath},''); } catch { /* navigation still works */ }
  });
  // atlas.js uses pushState for tabs, which doesn't emit hashchange.
  document.querySelector('.atlas-nav').addEventListener('click', event => {
    if (event.defaultPrevented && location.hash === '#paths') openRoute();
  });
  window.addEventListener('hashchange', openRoute);
  openRoute();
  window.addEventListener('pageshow', () => {
    const saved = history.state?.readingPath;
    if (!saved || $('paths').hidden) return;
    const target = [...($(saved.route)?.querySelectorAll('a') || [])].find(a => a.getAttribute('href') === saved.link);
    if (!target) return;
    let moved = false;
    const cancel = () => { moved = true; };
    const gestures = ['pointerdown','touchstart','wheel','keydown'];
    for (const name of gestures) window.addEventListener(name,cancel,{passive:true});
    const restore = () => {
      if (moved || !target.offsetHeight || history.state?.readingPath?.route !== saved.route) return;
      const y = saved.width === innerWidth ? saved.y : Math.max(document.querySelector('.route-bar').offsetHeight + 12,
                         Math.min(saved.y, innerHeight - target.offsetHeight - 12));
      const delta = target.getBoundingClientRect().top-y;
      if (Math.abs(delta)>2) window.scrollBy({top:delta,behavior:'instant'});
    };
    requestAnimationFrame(restore);
    // WebKit can apply its cached pixel offset after pageshow on rotation.
    setTimeout(() => {
      for (const name of gestures) window.removeEventListener(name,cancel);
      restore();
    }, 160);
  });
  const list = document.querySelector('.guide-list');
  const guides = Array.from(list.children);
  function refreshPosition(item) {
    if (!item.hasAttribute("data-pins")) return;
    try {
      const key = 'xhd.paper.'+item.dataset.id+'.cursor';
      const label = item.querySelector('[data-count]');
      const saved = localStorage.getItem(key);
      const cursor = saved === null ? -1 : item.dataset.pins.split(',').indexOf(String(Number(saved)+1));
      label.textContent = cursor > 0 && cursor < Number(label.dataset.count)
        ? '上次读到 '+(cursor+1)+' / '+label.dataset.count
        : label.dataset.keyCount+' 处重点 · '+label.dataset.count+' 条批注';
    } catch {}
  }
  const entries = guides.map(item => ({
    item, search: (item.textContent+' '+item.dataset.track+' '+item.dataset.search).toLowerCase()
  }));
  const pageSize = 20;
  let page = 1, matches = [];
  const nav = document.querySelector('.guide-nav');
  function renderPage(requested, navigate=false) {
    const total = Math.max(1, Math.ceil(matches.length / pageSize));
    page = Math.min(total, Math.max(1, Math.trunc(requested) || 1));
    const start = (page-1)*pageSize;
    const shown = new Set(matches.slice(start,start+pageSize));
    for (const item of guides) item.hidden = !shown.has(item);
    shown.forEach(refreshPosition);
    nav.hidden = total === 1;
    nav.querySelector('[data-step="-1"]').disabled = page === 1;
    nav.querySelector('[data-step="1"]').disabled = page === total;
    const picker = $('guide-page');
    if (picker.options.length !== total) {
      picker.replaceChildren(...Array.from({length:total}, (_,i) =>
        new Option('第 '+(i+1)+' / '+total+' 页', i+1)));
    }
    picker.value = page;
    if (navigate) {
      list.focus({preventScroll:true});
      list.scrollIntoView({block:'start',behavior:'instant'});
    }
  }
  function rememberGuides() {
    for (const id of guideFilters) {
      const value = $(id).value;
      if (value) url.searchParams.set(id, id === 'depth' && value === '逐段' ? 'full' : value);
      else url.searchParams.delete(id);
    }
    if (page > 1) url.searchParams.set('page',page);
    else url.searchParams.delete('page');
    url.hash = '';
    history.replaceState(null,'',url);
  }
  $('clear-guide').onclick = () => {
    for (const id of guideFilters) $(id).value = '';
    filter(1);
    rememberGuides();
    $('guide-q').focus();
  };
  function filter(requested) {
    $('clear-guide').hidden = !guideFilters.some(id => $(id).value);
    const query = $('guide-q').value.trim().toLowerCase();
    const level = $('level').value;
    matches = entries.filter(({item, search}) => {
      const matchesLevel = level === 'priority'
        ? item.dataset.level === '拓展' && item.dataset.priority === '优先'
        : !level || item.dataset.level === level;
      return matchesLevel && ['track','depth'].every(k => !$(k).value || $(k).value === item.dataset[k])
        && search.includes(query);
    }).map(({item}) => item);
    const core = matches.filter(g => g.dataset.level==='核心').length;
    const summary = level === 'priority' ? '优先拓展' : level;
    $('guide-count').textContent = '共 '+matches.length+' 篇' +
      (summary ? ' · '+summary : '　核心 '+core+' · 拓展 '+(matches.length-core));
    $('guide-empty').hidden = matches.length > 0;
    renderPage(requested);
  }
  for (const k of guideFilters) {
    if (k === 'guide-q') bindAtlasFilter($(k), () => filter(1), rememberGuides);
    else $(k).oninput = () => { filter(1); rememberGuides(); };
  }
  function changePage(requested) {
    renderPage(requested,true);
    rememberGuides();
  }
  $('guide-page').onchange = e => changePage(e.target.value);
  for (const button of nav.querySelectorAll('button')) {
    button.onclick = () => changePage(page+Number(button.dataset.step));
  }
  filter(url.searchParams.get('page'));
  window.addEventListener('paperclose', () => renderPage(page));
  window.addEventListener('pageshow', event => {
    if (event.persisted) renderPage(page);
  });
  const results = $('source-list');
  let all = [], offset = 0;
  const size = 6;
  function link(url,title) {
    const a = document.createElement('a');
    a.href = url;
    a.textContent = title;
    return a;
  }
  function taskPrompt({kind, question, primer, name, size, group: key}) {
    const task = document.createElement('p');
    task.className = 'study-task';
    const label = document.createElement('strong');
    label.textContent = kind;
    task.append(label, '　'+question, document.createElement('br'),
      link(base+'/article/'+primer+'/', '先读「'+name+'」'));
    if (size > 1 && !group) task.append('　',
      link('?group='+encodeURIComponent(key)+'#sources', '对读本组 '+size+' 篇 →'));
    return task;
  }
  function originalPages({pdf, pages, marks}) {
    const panel = document.createElement('details');
    panel.className = 'source-pages';
    const summary = document.createElement('summary');
    const version = pdf.match(/v\d+$/)?.[0] || '会议版';
    summary.textContent = '原文定位　' + version + ' · ' + pages + ' 页';
    const links = document.createElement('div');
    const groups = new Map([[1, ['首页']]]);
    for (const [label, page] of Object.entries(marks)) {
      if (!groups.has(page)) groups.set(page, []);
      groups.get(page).push(label);
    }
    for (const [page, labels] of [...groups].sort((a, b) => a[0] - b[0])) {
      const a = link(pdf + '#page=' + page, labels.join(' / ') + ' · 第 ' + page + ' 页 ↗');
      a.target = '_blank';
      a.rel = 'noopener';
      links.append(a);
    }
    const hint = document.createElement('p');
    hint.textContent = '页码按 PDF 从首页起算，依据标题与图表编号自动定位。若阅读器停在首页，可输入对应页码。';
    panel.append(summary, links, hint);
    return panel;
  }
  function show(start) {
    offset = start;
    const q = $('source-q').value.trim().toLowerCase(), status = $('guide-status').value;
    const topic = $('topic').value, tier = $('priority').value;
    const study = $('study').value;
    const question = topic && all.find(i => i.topic === topic)?.prompt;
    $('reading-question').hidden = !question;
    $('reading-question').textContent = question || '';
    const found = all.filter(item => (!status || item.depth === status ||
        (status === 'yes' && item.guide) || (status === 'withdrawn' && item.withdrawal))
      && (!topic || topic === item.topic) && (!tier || tier === item.priority)
      && (!group || item.study?.group === group)
      && (!study || (study === 'all' ? item.study : item.study?.kind === study))
      && (/^\d+\.\d{1,2}$/.test(q) ? item.chapters.includes(q)
        : [item.id,item.guide,item.title,item.first_author,item.topic,item.withdrawal,item.study?.name,item.study?.question,...item.labels].join(' ').toLowerCase().includes(q)));
    results.replaceChildren();
    found.slice(start,start+size).forEach(item => {
      const row = document.createElement('div');
      const title = link(item.url, (item.title || item.labels[0] || item.id) + ' ↗');
      title.target = '_blank';
      title.rel = 'noopener';
      row.append(title);
      const label = document.createElement('small');
      label.textContent = [item.priority, item.topic, item.labels[0], item.first_author].filter(Boolean).join(' · ');
      row.append(label);
      if (item.edition && item.edition!==item.url) row.append(link(item.edition,'会议版'));
      if (item.guide) row.append(link(base+'/article/'+(item.slug || item.id)+'/', item.depth+'精读'));
      for (const key of item.chapters) row.append(link(base+'/book/'+key.replace('.','-')+'/', '§ '+key));
      if (item.reading) row.append(
        link(base+'/article/source/'+item.reading.slug+'/', '原文自读与笔记'),
        originalPages(item.reading)
      );
      if (item.withdrawal) {
        const notice = document.createElement('p');
        notice.className = 'study-task';
        const label = document.createElement('strong');
        label.textContent = '已撤回';
        notice.append(label, '　' + item.withdrawal);
        row.append(notice);
      } else if (item.study && !group) row.append(taskPrompt(item.study));
      results.append(row);
    });
    $('source-count').textContent = found.length ? (start+1)+'–'+Math.min(start+size,found.length)+' / '+found.length : '没有匹配的来源';
    $('s-prev').disabled = !offset;
    $('s-next').disabled = offset+size >= found.length;
  }
  // Only the source lookup needs the full publication index.
  function loadSources() {
    if ($('sources').hidden) return;
    window.removeEventListener('hashchange',loadSources);
    fetch(base+'/papers.json').then(r => r.json()).then(items => {
      all = items;
      if (group) {
        const task = all.find(item => item.study?.group === group)?.study;
        $('study').value = '';
        $('study-group').prepend(task ? taskPrompt(task) : '找不到该组来源。');
      }
      const rank = ['优先','进阶','专题'];
      all.sort((a,b) => rank.indexOf(a.priority)-rank.indexOf(b.priority));
      for (const topic of [...new Set(items.map(i=>i.topic))].sort((a,b)=>a.localeCompare(b,'zh'))) {
        $('topic').add(new Option(topic,topic));
      }
      for (const [key, param] of [['source-q','source-q'],['topic','topic'],['priority','queue'],['guide-status','status']]) {
        const value = url.searchParams.get(param);
        if (value && !(key === 'priority' && value === 'priority')) $(key).value = value;
      }
      $('s-prev').onclick = () => show(offset-size);
      $('s-next').onclick = () => show(offset+size);
      for (const id of ['source-q','guide-status','topic','priority','study']) {
        if (id === 'source-q') bindAtlasFilter($(id), () => show(0));
        else $(id).oninput = () => show(0);
        $(id).addEventListener('change',syncFilter);
      }
      show(0);
    }).catch(() => { results.textContent = '索引加载失败，请刷新页面重试。'; });
  }
  window.addEventListener('hashchange',loadSources);
  loadSources();
})();
