/* 零依赖前端：主题 / 搜索 / 书签 / 目录高亮 / 复制代码 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';

  /* ── 主题 ── */
  $('#toggle-theme')?.addEventListener('click', () => {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('xhd.theme', t); } catch { /* 当前页仍可切换主题 */ }
  });

  /* ── 书页：记住读到哪里（书签）+ 右侧目录滚动高亮 ── */
  function initChapter() {
    const root = $('.layout[data-chapter]');
    if (!root) return;
    try { localStorage.setItem('xhd.book.vol-' + root.dataset.volume, root.dataset.chapter); } catch {}
    try { localStorage.setItem('xhd.last', JSON.stringify({ slug: root.dataset.chapter, t: root.dataset.title || document.title.split(' · ')[0], at: Date.now() })); } catch { /* 本地存储不可用 */ }
    const links = $$('.rail a[href^="#"]');
    const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { links.forEach(l => l.classList.remove('active')); map.get(e.target.id)?.classList.add('active'); }
    }), { rootMargin: '-10% 0px -80% 0px' });
    map.forEach((_, id) => { const el = document.getElementById(id); el && io.observe(el); });
  }

  // A cover opens the last location in this title. Its directory link stays fixed.
  const firstPage = new WeakMap();
  function refreshCovers() {
    for (const link of $$('a[data-book-key]')) {
      const key = link.dataset.bookKey;
      if (!firstPage.has(link)) firstPage.set(link, link.href);
      if (link.hasAttribute('data-resume')) {
        link.href = firstPage.get(link);
        link.removeAttribute('data-resume');
        link.removeAttribute('title');
        if (link.id === 'rs-start') $('span', link).textContent = '开始阅读';
      }
      try {
        let saved = localStorage.getItem('xhd.book.' + key);
        if (link.dataset.parts) {
          saved ||= JSON.parse(localStorage.getItem('xhd.last'))?.slug;
          const match = /^(\d+)-\d+(?:\/s\d+)?$/.exec(saved);
          if (!match || !link.dataset.parts.split(' ').includes(match[1])) continue;
          link.href = BASE + '/book/' + saved + '/?resume=1';
        } else {
          const match = /^(\d+)(?:#(s-\d+|exercise))?$/.exec(saved);
          if (!match || +match[1] < 1 || +match[1] > +link.dataset.chapters) continue;
          link.href = BASE + '/book/' + key + '/chapter-' + match[1] + '/' + (match[2] ? '#' + match[2] : '');
        }
        link.dataset.resume = '';
        link.title = '继续阅读';
        if (link.id === 'rs-start') $('span',link).textContent = '继续阅读';
      } catch { /* Reading without persistent storage starts at the first chapter. */ }
    }
  }
  window.addEventListener('pageshow', refreshCovers);
  window.addEventListener('storage', refreshCovers);
  document.addEventListener('bookmarkchange', refreshCovers);

  /* ── 文章页：目录高亮 ── */
  function initArticleToc() {
    const links = $$('.article ~ .rail a[href^="#"]');
    if (!links.length) return;
    const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { links.forEach(l => l.classList.remove('active')); map.get(e.target.id)?.classList.add('active'); }
    }), { rootMargin: '-10% 0px -80% 0px' });
    map.forEach((_, id) => { const el = document.getElementById(id); el && io.observe(el); });
  }

  /* ── 目录页：继续阅读（书签） ── */
  function initBookmark() {
    const start = $('#start'); if (!start) return;
    try {
      const last = JSON.parse(localStorage.getItem('xhd.last'));
      const a = $('#continue');
      if (!firstPage.has(start)) firstPage.set(start, start.href);
      const book = JSON.parse(localStorage.getItem('xhd.last.engineering'));
      if (book && book.at > (last?.at || 0) &&
          /^(ai-servers|llm-inference)\/chapter-[1-9]\d*\/(?:#(?:s-\d+|exercise))?$/.test(book.slug)) {
        start.href = BASE + '/book/' + book.slug;
        start.title = book.t;
      } else if (last && /^[1-9]\d*-\d+(?:\/s\d+)?$/.test(last.slug)) {
        start.href = BASE + '/book/' + last.slug + '/?resume=1';
        start.title = last.t;
      } else {
        start.href = firstPage.get(start);
        $('span', start).textContent = '开始阅读';
        start.removeAttribute('title');
        if (a) a.hidden = true;
        return;
      }
      $('span', start).textContent = '继续阅读';
      if (a) { a.href = start.href; a.textContent = '上次读到　' + start.title; a.hidden = false; }
    } catch { /* ignore */ }
  }

  window.addEventListener('pageshow', initBookmark);
  window.addEventListener('storage', initBookmark);
  document.addEventListener('bookmarkchange', initBookmark);

  /* ── 论文列表：过滤与 j/k 导航 ── */
  function initPosts() {
    const list = $('#post-list'); if (!list) return;
    const q = $('#post-q'), bar = $('#tag-filter'), total = $('#post-total');
    const rows = $$('li[data-tags]', list);
    let tag = '', cur = 0;
    const visible = () => rows.filter(r => !r.hidden);
    const mark = () => { const v = visible(); rows.forEach(r => r.classList.remove('sel')); v[Math.min(cur, v.length - 1)]?.classList.add('sel'); };
    const apply = () => {
      const k = q.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      rows.forEach(r => {
        r.hidden = (tag && !r.dataset.tags.split(',').includes(tag)) || !k.every(w => r.dataset.q.includes(w));
      });
      const n = visible().length;
      total.textContent = n === +total.dataset.total ? `共 ${n} 篇` : `找到 ${n} 篇，全部 ${total.dataset.total} 篇`;
      cur = 0; mark();
    };
    q.addEventListener('input', apply);
    bar?.addEventListener('click', e => {
      const b = e.target.closest('.tag'); if (!b) return;
      tag = b.dataset.tag; $$('.tag', bar).forEach(x => x.classList.toggle('on', x === b)); apply();
    });
    document.addEventListener('keydown', e => {
      if (list.closest("[hidden]") || e.metaKey || e.ctrlKey || e.altKey || overlay.open) return;
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
      if (typing && document.activeElement !== q) return;
      if (typing) { if (e.key === 'Escape') { q.value = ''; apply(); q.blur(); } if (e.key === 'Enter' && document.activeElement === q) $('.sel a', list)?.click(); return; }
      const n = visible().length;
      if (e.key === 'j') { cur = Math.max(0, Math.min(cur + 1, n - 1)); mark(); $('.sel', list)?.scrollIntoView({ block: 'nearest' }); }
      else if (e.key === 'k') { cur = Math.max(cur - 1, 0); mark(); $('.sel', list)?.scrollIntoView({ block: 'nearest' }); }
      else if (e.key === 'Enter' && document.activeElement === document.body) $('.sel a', list)?.click();
      else if (e.key === 'f') { e.preventDefault(); q.focus(); }
    });
    mark();
  }

  /* ── 文章页：阅读进度 ── */
  function initReading() {
    const bar = $('#read-bar i'), pct = $('#read-pct'), art = $('.article .prose');
    if (!bar || !art) return;
    let frame, percent;
    function paint() {
      frame = 0;
      const r = art.getBoundingClientRect(), h = r.height - innerHeight * .6;
      const p = Math.max(0, Math.min(1, -r.top / Math.max(h, 1)));
      bar.style.transform = 'scaleX(' + p + ')';
      if (pct && percent !== Math.round(p * 100)) {
        percent = Math.round(p * 100);
        pct.textContent = percent + '%';
      }
    }
    const tick = () => { frame ||= requestAnimationFrame(paint); };
    addEventListener('scroll', tick, { passive: true });
    addEventListener('resize', tick);
    addEventListener('pageshow', tick);
    new ResizeObserver(tick).observe(art);
    tick();
  }

  /* 全站搜索。批注索引按需载入，在后台线程中排序。 */
  const overlay = $('#search'), input = $('#search-input'), list = $('#search-results');
  const status = $('#find-status');
  let scope = 'all', worker, timer, releaseTimer, request = 0, sel = -1, composing = false;
  // 批注全文有独立的大索引。短时重复搜索保留缓存，长时间阅读或离开页面时释放。
  function releaseIndex() {
    clearTimeout(releaseTimer);
    worker?.terminate();
    worker = null;
  }
  addEventListener('pagehide', () => {
    clearTimeout(timer);
    if (overlay.open) overlay.close();
    releaseIndex();
  });
  const suggestions = {
    all: ['注意力', 'KV cache', 'Transformer', '量化', '部署'],
    book: ['1.1 线性代数', '因果掩码', '模型评测', '推理引擎'],
    paper: ['FlashAttention', 'PagedAttention', 'GQA', 'DistServe'],
    lab: ['显存', '调度', '超时', '昇腾', '链路'],
    notes: ['消融实验', '推理成本', '缩放因子']
  };
  function highlight(el, value, words) {
    // Only match literal terms, even in equations and code.
    const text = value.toLowerCase();
    let start = 0;
    while (start < text.length) {
      const pos = Math.min(...words.map(w => {
        const i = text.indexOf(w, start);
        return i < 0 ? Infinity : i;
      }));
      if (!isFinite(pos)) break;
      const len = words.find(w => text.startsWith(w, pos)).length;
      const mark = document.createElement('mark');
      mark.textContent = value.slice(pos,pos+len);
      el.append(value.slice(start,pos), mark);
      start = pos+len;
    }
    el.append(value.slice(start));
  }
  function choose(i) {
    const items = list.children;
    if (!items.length) return;
    items[sel]?.classList.remove('sel');
    sel = (i + items.length) % items.length;
    items[sel].classList.add('sel');
    const box = list.getBoundingClientRect(), row = items[sel].getBoundingClientRect();
    if (row.top < box.top) list.scrollTop += row.top - box.top;
    if (row.bottom > box.bottom) list.scrollTop += row.bottom - box.bottom;
  }
  function receive({data}) {
    if (data.id !== request || !overlay.open) return;
    if (data.failed) { status.textContent = '索引载入失败，请检查网络后重新搜索。'; return; }
    const {total, rows, words} = data;
    status.textContent = total ? '找到 ' + total.toLocaleString() + ' 项' + (total > rows.length ? '，显示前 ' + rows.length + ' 项' : '')
      : scope === 'all' ? '没有匹配的内容，可切换到「批注全文」查找正文。' : '没有匹配的内容，请换一个关键词。';
    for (const row of rows) {
      const li = document.createElement('div'), a = document.createElement('a');
      a.href = row.u;
      const tag = document.createElement('span'), label = document.createElement('span');
      tag.className = 'k'; tag.textContent = row.k;
      label.className = 's'; highlight(label, row.s, words);
      a.append(tag); highlight(a, row.t, words);
      a.append(label); li.append(a); list.append(li);
    }
    choose(0);
  }
  function search() {
    if (composing || !overlay.open) return;
    clearTimeout(timer);
    const id = ++request, query = input.value.trim();
    list.replaceChildren(); sel = -1;
    if (!query) {
      status.textContent = scope === 'notes' ? '输入关键词，在全部论文批注中搜索。' : '试试这些关键词';
      for (const word of suggestions[scope]) {
        const b = document.createElement('button');
        b.type = 'button'; b.textContent = word;
        b.onclick = () => { input.value = word; input.focus(); search(); };
        list.append(b);
      }
      return;
    }
    status.textContent = scope === 'notes' ? '正在搜索论文批注…' : '搜索中…';
    timer = setTimeout(() => {
      if (!worker) {
        worker = new Worker(BASE + '/static/js/find.js');
        worker.onmessage = receive;
        worker.onerror = e => {
          if (e.currentTarget !== worker) return;
          releaseIndex();
          status.textContent = '无法启动搜索，请刷新页面重试。';
        };
      }
      worker.postMessage({query, scope, id, base:BASE});
    }, 110);
  }
  function setScope(key) {
    scope = key;
    for (const b of $$('[data-scope]',overlay)) b.setAttribute('aria-pressed', b.dataset.scope === scope);
    input.placeholder = scope === 'notes' ? '搜索论文批注正文…' : '搜索章节、论文、实验…';
    input.focus(); search();
  }
  // iOS 软键盘只改变可视视口，100dvh 仍可能包含键盘。页面缩放时保留系统平移。
  const visual = window.visualViewport;
  let fitFrame;
  function fitSearch() {
    fitFrame = 0;
    if (!visual || visual.scale > 1.05) return;
    const height = Math.round(visual.height);
    const keyboard = innerHeight - height > 90;
    overlay.toggleAttribute('data-keyboard',keyboard);
    overlay.toggleAttribute('data-compact',keyboard && height < 210);
    overlay.style.setProperty('--visible-height',height + 'px');
    overlay.style.setProperty('--keyboard-offset',Math.max(0,Math.round(visual.offsetTop)) + 'px');
  }
  const scheduleFit = () => { fitFrame ||= requestAnimationFrame(fitSearch); };
  function openSearch() {
    if ($('dialog[open]') || document.documentElement.classList.contains('rd-on')) return;
    clearTimeout(releaseTimer);
    input.value = '';
    fitSearch();
    visual?.addEventListener('resize',scheduleFit);
    visual?.addEventListener('scroll',scheduleFit);
    addEventListener('resize',scheduleFit);
    overlay.showModal(); setScope('all');
  }
  $('#open-search')?.addEventListener('click',openSearch);
  $('#hide-keyboard')?.addEventListener('click', () => input.blur());
  $('#search-close').onclick = () => overlay.close();
  overlay.onclick = e => {
    if (e.target === overlay || e.target.closest('a')) overlay.close();
    if (e.target.dataset.scope) setScope(e.target.dataset.scope);
  };
  overlay.onclose = () => {
    if (overlay.open) return;
    visual?.removeEventListener('resize',scheduleFit);
    visual?.removeEventListener('scroll',scheduleFit);
    removeEventListener('resize',scheduleFit);
    cancelAnimationFrame(fitFrame);
    composing = false;
    clearTimeout(timer); request++;
    if (worker) releaseTimer = setTimeout(releaseIndex,30000);
  };
  input.addEventListener('compositionstart', () => {
    composing = true;
    clearTimeout(timer); request++;
  });
  input.addEventListener('compositionend', () => { composing = false; search(); });
  input.addEventListener('input', e => { if (!e.isComposing) search(); });
  input.addEventListener('keydown', e => {
    if (composing || e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Escape') { e.preventDefault(); overlay.close(); return; }
    if (e.key === 'Enter' && overlay.hasAttribute('data-keyboard')) {
      e.preventDefault(); input.blur(); return;
    }
    if (!list.querySelector('a')) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); choose(sel + (e.key === 'ArrowDown' ? 1 : -1));
    } else if (e.key === 'Enter') { e.preventDefault(); $('.sel a',list)?.click(); }
  });
  document.addEventListener('keydown', e => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable;
    if (e.isComposing || e.defaultPrevented || $('dialog[open]:not(#search)')) return;
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
      e.preventDefault(); openSearch();
    }
  });

  /* ── boot ── */
  initChapter(); initArticleToc(); initPosts(); initReading(); initBookmark();
})();
