/* 零依赖前端：主题 / 搜索 / 学习进度 / 今日任务 / 目录高亮 / 复制代码 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';
  const KEY = 'xhd.progress.v1';
  const START = 'xhd.start';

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
  const pct = (ids) => ids.length ? Math.round(ids.filter(i => done[i]).length * 100 / ids.length) : 0;

  /* ── 章节页：勾选 ── */
  function initChapter() {
    const root = $('.layout[data-chapter]');
    if (!root) return;
    const boxes = $$('input[data-pid]');
    const update = () => {
      const n = boxes.filter(b => b.checked).length;
      const p = boxes.length ? Math.round(n * 100 / boxes.length) : 0;
      $('#chapter-pct').textContent = p + '%';
      $('#chapter-bar').style.width = p + '%';
      $$('[data-section]').forEach(s => {
        s.querySelector('[data-sec-count]').textContent = $$('input:checked', s).length;
      });
    };
    boxes.forEach(b => {
      b.checked = !!done[b.dataset.pid];
      b.addEventListener('change', () => {
        b.checked ? (done[b.dataset.pid] = 1) : delete done[b.dataset.pid];
        save(); update();
      });
    });
    $('#check-all')?.addEventListener('click', () => {
      if (!confirm('把本章所有知识点标记为已完成？')) return;
      boxes.forEach(b => { b.checked = true; done[b.dataset.pid] = 1; }); save(); update();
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
    if (txt) txt.textContent = `总进度 ${p}%（${all.filter(i => done[i]).length} / ${all.length}）· 进度保存在本机浏览器，可在「计划」页导出备份。`;
  }
  async function initAggregates() {
    const kind = document.body.dataset.page;
    if (!['home', 'book', 'plan'].includes(kind)) return;
    const s = await structure();
    setOverall(s);
    if (kind === 'book') {
      Object.entries(s.chapters).forEach(([slug, ids]) => {
        const p = pct(ids);
        const t = $(`[data-pct-for="${slug}"]`), b = $(`[data-bar-for="${slug}"]`);
        if (t) t.textContent = p + '%'; if (b) b.style.width = p + '%';
      });
    }
    if (kind === 'plan') {
      s.days.forEach((ids, i) => {
        const p = pct(ids), el = $(`[data-day-pct="${i + 1}"]`);
        if (el) el.textContent = p + '%';
        $(`#d${i + 1}`)?.classList.toggle('done', p === 100);
      });
      for (let w = 0; w * 5 < s.days.length; w++) {
        const ids = s.days.slice(w * 5, w * 5 + 5).flat();
        const el = $(`[data-week-pct="${w + 1}"]`); if (el) el.textContent = pct(ids) + '%';
      }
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
    if (document.body.dataset.page === 'home') {
      if (!start || !s) return;
      const n = Math.min(dayNumber(start), s.days.length);
      const sec = $('#today'), body = $('#today-body');
      if (!sec || n < 1) return;
      const wd = new Date().getDay(), weekend = wd === 0 || wd === 6;
      const p = pct(s.days[n - 1]);
      sec.hidden = false;
      body.innerHTML = `<p><b>Day ${n}</b> · Week ${Math.ceil(n / 5)} · 完成 <b>${p}%</b>${weekend ? ' · 今天是周末，休息 :)' : ''}</p>
        <p><a class="btn" href="${BASE}/plan/#d${n}">打开今日任务 →</a></p>`;
    }
    if (document.body.dataset.page === 'plan') {
      const input = $('#start-date'), info = $('#start-info');
      if (start) input.value = start;
      const mark = () => {
        $$('.day.today').forEach(e => e.classList.remove('today'));
        const st = localStorage.getItem(START);
        if (!st) return;
        const n = dayNumber(st);
        const el = $(`#d${n}`);
        if (el) { el.classList.add('today'); el.closest('details')?.setAttribute('open', ''); info.textContent = `今天是 Day ${n}（Week ${Math.ceil(n / 5)}）。`; }
        else info.textContent = n < 1 ? `开始日期在未来。` : `已超过计划的最后一天，恭喜！`;
      };
      $('#save-start').addEventListener('click', () => { if (input.value) { localStorage.setItem(START, input.value); mark(); } });
      $('#clear-start').addEventListener('click', () => { localStorage.removeItem(START); input.value = ''; mark(); info.textContent = '已清除。'; });
      mark();
      if (location.hash) document.getElementById(location.hash.slice(1))?.closest('details')?.setAttribute('open', '');
      $('#export').addEventListener('click', () => {
        const blob = new Blob([JSON.stringify({ v: 1, start: localStorage.getItem(START), done }, null, 1)], { type: 'application/json' });
        const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `llm-book-progress-${new Date().toISOString().slice(0, 10)}.json` });
        a.click(); URL.revokeObjectURL(a.href);
      });
      $('#import').addEventListener('change', async e => {
        try {
          const data = JSON.parse(await e.target.files[0].text());
          if (!data.done) throw 0;
          done = { ...done, ...data.done }; save();
          if (data.start) localStorage.setItem(START, data.start);
          location.reload();
        } catch { alert('文件格式不正确'); }
      });
      $('#reset').addEventListener('click', () => {
        if (confirm('确定清空全部进度？此操作不可撤销（建议先导出）。')) { localStorage.removeItem(KEY); location.reload(); }
      });
    }
  }

  /* ── 文章标签过滤 ── */
  function initTags() {
    const bar = $('#tag-filter'); if (!bar) return;
    bar.addEventListener('click', e => {
      const b = e.target.closest('.tag'); if (!b) return;
      $$('.tag', bar).forEach(x => x.classList.toggle('on', x === b));
      $$('#post-list li[data-tags]').forEach(li => {
        li.hidden = b.dataset.tag && !li.dataset.tags.split(',').includes(b.dataset.tag);
      });
    });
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
  initChapter(); initArticleToc(); initTags(); initCopy();
  initAggregates().then(initToday);
})();
