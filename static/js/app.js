/* 零依赖前端：主题 / 搜索 / 学习进度 / 今日任务 / 目录高亮 / 复制代码 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';
  const KEY = 'xhd.progress.v1';
  const START = 'xhd.start';

  const pad2 = n => String(n).padStart(2, '0');
  const todayISO = () => { const d = new Date(); return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`; };

  /* ── 存储 ── */
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
  let done = load();
  const save = () => localStorage.setItem(KEY, JSON.stringify(done));

  /* ── 主题 ── */
  $('#toggle-theme')?.addEventListener('click', () => {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    localStorage.setItem('xhd.theme', t);
  });

  /* ── 结构数据（章节/天 -> 知识点 id） ── */
  let structPromise;
  const structure = () => (structPromise ||= fetch(`${BASE}/structure.json`).then(r => r.json()));

  /* ── 一次性迁移：没有写笔记的知识点，打卡记录恢复为「未完成」（原记录备份在本机，可撤销） ── */
  const MIG = 'xhd.mig.notes-v2', BACKUP = 'xhd.progress.backup-pre-notes';
  window.xhdReady = (async () => {
    if (localStorage.getItem(MIG)) return;
    try {
      const w = new Set((await structure()).written || []);
      done = load();
      const removed = {};
      Object.keys(done).forEach(id => { if (!w.has(id)) { removed[id] = done[id]; delete done[id]; } });
      const n = Object.keys(removed).length;
      if (n) {
        let old = {}; try { old = JSON.parse(localStorage.getItem(BACKUP)) || {}; } catch { /* ignore */ }
        localStorage.setItem(BACKUP, JSON.stringify({ ...old, ...removed })); save();
        localStorage.removeItem('xhd.mig.notice-dismissed');
      }
      localStorage.setItem(MIG, JSON.stringify({ at: todayISO(), removed: n, kept: Object.keys(done).length }));
    } catch { /* 网络失败：下次再迁移 */ }
  })();
  const pct = (ids) => ids.length ? Math.round(ids.filter(i => done[i]).length * 100 / ids.length) : 0;

  /* ── 章节页：勾选 ── */
  function initChapter() {
    const root = $('.layout[data-chapter]');
    if (!root) return;
    localStorage.setItem('xhd.last', JSON.stringify({ slug: root.dataset.chapter, t: document.title.split(' · ')[0], at: Date.now() }));
    const boxes = $$('input[data-pid]');
    const update = () => {
      const pids = [...new Set(boxes.map(b => b.dataset.pid))];   // 同一个点可能有多个勾选框（目录 + 标题旁）
      const n = pids.filter(id => done[id]).length;
      const p = pids.length ? Math.round(n * 100 / pids.length) : 0;
      $('#chapter-pct').textContent = p + '%';
      $('#chapter-bar').style.width = p + '%';
      $$('[data-section]').forEach(s => {
        s.querySelector('[data-sec-count]').textContent = $$('input:checked', s).length;
      });
    };
    boxes.forEach(b => {
      b.checked = !!done[b.dataset.pid];
      b.addEventListener('change', () => {
        b.checked ? (done[b.dataset.pid] = todayISO()) : delete done[b.dataset.pid];
        boxes.forEach(o => { if (o.dataset.pid === b.dataset.pid) o.checked = b.checked; });
        save(); update();
      });
    });
    $('#check-all')?.addEventListener('click', () => {
      if (!confirm('把本章所有知识点标记为已完成？')) return;
      boxes.forEach(b => { b.checked = true; if (!done[b.dataset.pid]) done[b.dataset.pid] = todayISO(); }); save(); update();
    });
    $('#uncheck-all')?.addEventListener('click', () => {
      if (!confirm('清除本章的全部进度？')) return;
      boxes.forEach(b => { b.checked = false; delete done[b.dataset.pid]; }); save(); update();
    });
    update();
    // 目录滚动高亮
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

  /* ── 聚合进度（目录 / 首页 / 计划） ── */
  function setOverall(s) {
    const all = Object.values(s.chapters).flat();
    const p = pct(all);
    const bar = $('#overall-bar'), txt = $('#overall-text');
    if (bar) bar.style.width = p + '%';
    if (txt) txt.textContent = `总进度 ${p}%（${all.filter(i => done[i]).length} / ${all.length}）· 进度保存在本机浏览器，可在 About 的打卡面板导出备份。`;
  }
  async function initAggregates() {
    const kind = document.body.dataset.page;
    if (!['home', 'book'].includes(kind)) return;
    const s = await structure();
    setOverall(s);
    if (kind === 'book') {
      try {
        const last = JSON.parse(localStorage.getItem('xhd.last'));
        const a = $('#continue');
        if (last && a) { a.href = `${BASE}/book/${last.slug}/`; a.textContent = `继续阅读 · ${last.t}`; a.hidden = false; }
      } catch { /* ignore */ }
      Object.entries(s.chapters).forEach(([slug, ids]) => {
        const p = pct(ids);
        const m = $(`[data-mk-for="${slug}"]`);
        if (m) { m.textContent = p === 0 ? '○' : p === 100 ? '●' : '◐'; m.closest('li').classList.toggle('read', p === 100); m.closest('a').title = p + '%'; }
      });
    }
    return s;
  }

  /* ── 学习日历：起始日 -> 今天是第几个学习日 ── */
  const dayNumber = (startISO, now = new Date()) => {
    const a = new Date(startISO + 'T00:00:00'), b = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    if (b < a) return 0;
    let n = 0;
    for (let d = new Date(a); d <= b; d.setDate(d.getDate() + 1)) { const w = d.getDay(); if (w !== 0 && w !== 6) n++; }
    return n; // 周末返回的是已过去的学习日数（不新增）
  };

  async function initToday(s) {
    const start = localStorage.getItem(START);
    if (!start) return;
    const wd = new Date().getDay(), weekend = wd === 0 || wd === 6;
    s = s || await structure();
    const n = Math.min(dayNumber(start), s.days.length);
    if (n < 1) return;
    const p = pct(s.days[n - 1]);
    // 导航栏小圆点：今天（工作日）的任务还没打完
    const dot = $('#nav-dot'); if (dot && !weekend && p < 100) dot.hidden = false;
    if (document.body.dataset.page === 'home') {
      const sec = $('#today'), body = $('#today-body');
      if (!sec) return;
      sec.hidden = false;
      body.innerHTML = `<p><b>Day ${n}</b> · Week ${Math.ceil(n / 5)} · 完成 <b>${p}%</b>${weekend ? ' · 今天是周末，休息 :)' : ''}</p>
        <p><a class="btn" href="${BASE}/about/#day-${n}">打开今日任务 →</a></p>`;
    }
  }

  /* ── 文章列表：grep 过滤 + j/k 导航 ── */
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
      total.textContent = n === +total.dataset.total ? `total ${n}` : `${n} of ${total.dataset.total} match`;
      cur = 0; mark();
    };
    q.addEventListener('input', apply);
    bar?.addEventListener('click', e => {
      const b = e.target.closest('.tag'); if (!b) return;
      tag = b.dataset.tag; $$('.tag', bar).forEach(x => x.classList.toggle('on', x === b)); apply();
    });
    document.addEventListener('keydown', e => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
      if (typing) { if (e.key === 'Escape') { q.value = ''; apply(); q.blur(); } if (e.key === 'Enter' && document.activeElement === q) $('.sel a', list)?.click(); return; }
      const n = visible().length;
      if (e.key === 'j') { cur = Math.min(cur + 1, n - 1); mark(); $('.sel', list)?.scrollIntoView({ block: 'nearest' }); }
      else if (e.key === 'k') { cur = Math.max(cur - 1, 0); mark(); $('.sel', list)?.scrollIntoView({ block: 'nearest' }); }
      else if (e.key === 'Enter') $('.sel a', list)?.click();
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
  function initCopy() {
    $$('.prose .codehilite').forEach(box => {
      const btn = Object.assign(document.createElement('button'), { className: 'btn-ghost copy', textContent: 'copy', type: 'button' });
      btn.addEventListener('click', async () => {
        await navigator.clipboard.writeText($('pre', box).innerText);
        btn.textContent = 'copied'; setTimeout(() => (btn.textContent = 'copy'), 1200);
      });
      box.appendChild(btn);
    });
  }

  /* ── 搜索 ── */
  const overlay = $('#search'), input = $('#search-input'), list = $('#search-results');
  let index = null, sel = 0, results = [];
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  async function openSearch() {
    overlay.hidden = false; input.value = ''; list.innerHTML = ''; input.focus();
    index ||= await fetch(`${BASE}/search.json`).then(r => r.json());
  }
  const closeSearch = () => { overlay.hidden = true; };
  function run() {
    const q = input.value.trim().toLowerCase();
    if (!q || !index) { list.innerHTML = ''; return; }
    const toks = q.split(/\s+/);
    results = [];
    for (const it of index) {
      const t = it.t.toLowerCase(), hay = t + ' ' + (it.s || '').toLowerCase() + ' ' + (it.x || '').toLowerCase();
      if (!toks.every(k => hay.includes(k))) continue;
      let score = 0;
      for (const k of toks) score += (t.startsWith(k) ? 3 : t.includes(k) ? 2 : 1);
      if (it.k !== '点') score += 1.5;
      results.push([score, it]);
      if (results.length > 800) break;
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
    } else if (e.key === 'Enter' && results[sel]) location.href = results[sel].u;
  });
  document.addEventListener('keydown', e => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) { e.preventDefault(); openSearch(); }
    else if (e.key === 'Escape' && !overlay.hidden) closeSearch();
  });

  /* ── boot ── */
  initChapter(); initArticleToc(); initPosts(); initReading(); initCopy();
  initAggregates().then(initToday);
})();
