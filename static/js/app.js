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
    try { localStorage.setItem('xhd.last', JSON.stringify({ slug: root.dataset.chapter, t: root.dataset.title || document.title.split(' · ')[0], at: Date.now() })); } catch { /* 本地存储不可用 */ }
    const links = $$('.rail a[href^="#"]');
    const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { links.forEach(l => l.classList.remove('active')); map.get(e.target.id)?.classList.add('active'); }
    }), { rootMargin: '-10% 0px -80% 0px' });
    map.forEach((_, id) => { const el = document.getElementById(id); el && io.observe(el); });
  }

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
      if (!last || !/^[1-9]\d*-\d+(?:\/s\d+)?$/.test(last.slug)) return;
      start.href = `${BASE}/book/${last.slug}/?resume=1`;
      $('span', start).textContent = '继续阅读';
      start.title = last.t;
      if (a) { a.href = start.href; a.textContent = `上次读到　${last.t}`; a.hidden = false; }
    } catch { /* ignore */ }
  }

  window.addEventListener('pageshow', initBookmark);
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
      if (list.closest("[hidden]") || e.metaKey || e.ctrlKey || e.altKey || !overlay.hidden) return;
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
    const tick = () => {
      const r = art.getBoundingClientRect(), h = r.height - innerHeight * .6;
      const p = Math.max(0, Math.min(1, -r.top / Math.max(h, 1)));
      bar.style.width = (p * 100).toFixed(1) + '%';
      if (pct) pct.textContent = Math.round(p * 100) + '%';
    };
    addEventListener('scroll', tick, { passive: true }); addEventListener('resize', tick); tick();
  }

  /* ── 代码复制 ── */
  function initCopy(root = document) {
    $$('.prose .codehilite', root).forEach(box => {
      if ($('.copy', box)) return;
      const btn = Object.assign(document.createElement('button'), { className: 'btn-ghost copy', textContent: 'copy', type: 'button' });
      btn.addEventListener('click', async () => {
        await navigator.clipboard.writeText($('pre', box).innerText);
        btn.textContent = 'copied'; setTimeout(() => (btn.textContent = 'copy'), 1200);
      });
      box.appendChild(btn);
    });
  }

  window.xhdCopy = initCopy;   // 阅读器里换了新内容后再调用

  /* ── 搜索 ── */
  const overlay = $('#search'), input = $('#search-input'), list = $('#search-results');
  let index = null, sel = 0, results = [], opener;
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  async function openSearch() {
    if (!overlay.hidden) return;
    opener = document.activeElement;
    overlay.hidden = false; input.value = ''; list.innerHTML = ''; input.focus();
    results = [];
    try {
      index ||= await fetch(`${BASE}/search.json`).then(r => r.json());
      run();
    } catch { list.innerHTML = '<li class="empty">搜索索引加载失败，请稍后重试。</li>'; }
  }
  const closeSearch = () => { overlay.hidden = true; opener?.focus(); };
  list?.addEventListener('click', e => { if (e.target.closest('a')) closeSearch(); });
  overlay?.addEventListener('keydown', e => {
    if (e.key !== 'Tab') return;
    const last = $('li:last-child a', list) || input;
    if (e.shiftKey && document.activeElement === input) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); input.focus(); }
  });
  function run() {
    const q = input.value.trim().toLowerCase();
    if (!q || !index) { results = []; list.innerHTML = ''; return; }
    const toks = q.split(/\s+/);
    results = [];
    for (const it of index) {
      const t = it.t.toLowerCase(), hay = t + ' ' + (it.s || '').toLowerCase() + ' ' + (it.x || '').toLowerCase();
      if (!toks.every(k => hay.includes(k))) continue;
      let score = 0;
      for (const k of toks) score += (t.startsWith(k) ? 3 : t.includes(k) ? 2 : 1);
      if (it.k !== '点') score += 1.5;
      if (it.s?.endsWith(' · 正文') || ['论文','精读','项目'].includes(it.k)) score += 1;
      results.push([score, it]);
    }
    results.sort((a, b) => b[0] - a[0]);
    results = results.slice(0, 30).map(r => r[1]);
    sel = 0; render(toks);
  }
  function render(toks) {
    if (!results.length) { list.innerHTML = '<li class="empty">没有匹配项</li>'; return; }
    const re = new RegExp('(' + toks.map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi');
    list.innerHTML = results.map((r, i) =>
      `<li class="${i === sel ? 'sel' : ''}"><a href="${r.u}"><span class="k">${r.k}</span>${esc(r.t).replace(re, '<mark>$1</mark>')}<span class="s">${esc(r.s || '')}</span></a></li>`).join('');
  }
  $('#open-search')?.addEventListener('click', openSearch);
  overlay?.addEventListener('click', e => { if (e.target === overlay) closeSearch(); });
  input?.addEventListener('input', run);
  input?.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); sel = (sel + (e.key === 'ArrowDown' ? 1 : -1) + results.length) % Math.max(results.length, 1);
      $$('li', list).forEach((li, i) => li.classList.toggle('sel', i === sel));
      $('li.sel', list)?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter' && results[sel]) { closeSearch(); location.href = results[sel].u; }
  });
  document.addEventListener('keydown', e => {
    if ($('.reading-dialog[open]')) return;
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) { e.preventDefault(); openSearch(); }
    else if (e.key === 'Escape' && !overlay.hidden) closeSearch();
  });

  /* ── boot ── */
  initChapter(); initArticleToc(); initPosts(); initReading(); initCopy(); initBookmark();
})();

// 独立查看插图，保留阅读位置和交互组件当前状态。
(() => {
  window.xhdFigures = root => {
    for (const fig of root.querySelectorAll('.prose .fig')) {
      if (fig.querySelector('.figure-expand')) continue;
      const caption = fig.querySelector('figcaption');
      if (!caption || (fig.matches('.widget') && !fig.querySelector('svg'))) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'figure-expand';
      button.textContent = '放大';
      button.setAttribute('aria-label', '放大' + (caption.querySelector('b')?.textContent || '插图'));
      caption.prepend(button);
    }
  };
  window.xhdFigures(document);
  document.addEventListener('click', event => {
    const trigger = event.target.closest('.figure-expand, .prose .fig:not(.widget) > svg');
    if (!trigger) return;
    const fig = trigger.closest('.fig');
    const svg = fig.querySelector('svg');
    if (!svg) return;
    const dialog = document.createElement('dialog');
    dialog.className = 'figure-view';
    dialog.setAttribute('aria-label', '放大查看插图');
    dialog.innerHTML = '<button type="button">关闭</button><div class="fig"></div>';
    const copy = svg.cloneNode(true);
    copy.querySelectorAll('[tabindex]').forEach(el => el.removeAttribute('tabindex'));
    dialog.querySelector('.fig').append(copy);
    dialog.addEventListener('click', e => {
      if (e.target === dialog || e.target.closest('button')) dialog.close();
    });
    dialog.addEventListener('close', () => dialog.remove(), { once: true });
    (document.fullscreenElement || document.body).append(dialog);
    dialog.showModal();
  });
})();
