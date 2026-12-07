/* About 页「每日打卡」：三张点阵图 + 当日任务面板。
 * 数据来自 plan.json（由大纲生成，知识点与目录逐点对应）；进度与章节页共用 localStorage。
 * done[id] = 'YYYY-MM-DD'（勾选当天日期）；旧版本写入的 1 也兼容，只是不计入日期热力图。 */
(() => {
  'use strict';
  const root = document.getElementById('checkin');
  if (!root) return;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';
  const KEY = 'xhd.progress.v1', START = 'xhd.start';
  const WD = ['日', '一', '二', '三', '四', '五', '六'];

  const pad = n => String(n).padStart(2, '0');
  const iso = d => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const parse = s => new Date(s + 'T00:00:00');
  const TODAY = iso(new Date());
  const isWeekend = d => d.getDay() === 0 || d.getDay() === 6;
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
  let done = load();
  const save = () => localStorage.setItem(KEY, JSON.stringify(done));

  /* 学习日编号：从开始日起，只数周一到周五 */
  const dayNumber = (start, now = new Date()) => {
    const a = parse(start), b = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    if (b < a) return 0;
    let n = 0;
    for (const d = new Date(a); d <= b; d.setDate(d.getDate() + 1)) if (!isWeekend(d)) n++;
    return n;
  };
  const dateOfDay = (start, n) => {
    const d = parse(start); let k = 0;
    while (true) { if (!isWeekend(d) && ++k === n) return d; d.setDate(d.getDate() + 1); }
  };

  (window.xhdReady || Promise.resolve()).then(() => { done = load(); return fetch(`${BASE}/plan.json`); }).then(r => r.json()).then(init).catch(() => {
    $('#ck-status').textContent = '无法加载 plan.json，请刷新重试。';
  });

  function init(plan) {
    const wr = new Set(plan.parts.flatMap(p => p.chapters.flatMap(c => c.w || [])));   // 已写成正文的知识点
    const st = $('#ck-status');
    let mig = null; try { mig = JSON.parse(localStorage.getItem('xhd.mig.notes-v2')); } catch { /* ignore */ }
    if (mig && mig.removed && !localStorage.getItem('xhd.mig.notice-dismissed')) {
      st.className = 'ck-notice';
      st.innerHTML = `<b>已按实际情况调整</b> 把 <b>${mig.removed}</b> 个「还没写正文」的知识点恢复成了未完成（${mig.kept} 个已有正文的保留）。
        点阵里<i class="dot wr"></i>浅色格子 = 已写成正文，可以放心阅读打卡；其余等正文写好再打卡。
        <button class="btn-ghost" id="mig-undo" type="button">撤销恢复</button><button class="btn-ghost" id="mig-ok" type="button">知道了</button>`;
      $('#mig-ok').onclick = () => { localStorage.setItem('xhd.mig.notice-dismissed', '1'); st.remove(); };
      $('#mig-undo').onclick = () => {
        try { done = { ...JSON.parse(localStorage.getItem('xhd.progress.backup-pre-notes') || '{}'), ...load() }; save(); } catch { /* ignore */ }
        localStorage.setItem('xhd.mig.notice-dismissed', '1'); location.reload();
      };
    } else st.remove();
    $$('[data-ck-body]').forEach(e => (e.hidden = false));

    /* ── 索引：知识点 id -> 位置信息 ── */
    const pts = {}, dayIds = [];
    plan.days.forEach((d, i) => {
      const ids = [];
      d.items.forEach(it => it.p.forEach(([id, t, m]) => {
        pts[id] = { t, m, day: i + 1, c: it.c, tt: it.t, si: it.si, st: it.st, slug: it.s };
        ids.push(id);
      }));
      dayIds.push(ids);
    });
    const N = plan.days.length, TOTAL = plan.total;
    const isDone = id => !!done[id];
    const dayPct = i => { const a = dayIds[i - 1]; return a.length ? a.filter(isDone).length / a.length : 0; };
    const level = p => (p === 0 ? 0 : p < .34 ? 1 : p < .67 ? 2 : p < 1 ? 3 : 4);

    let start = localStorage.getItem(START) || '';
    const curDay = () => {
      if (!start) return 0;
      const n = dayNumber(start);
      return Math.min(n, N);
    };
    const todayIsStudy = () => !isWeekend(new Date());
    let sel = 0;

    /* ── 1. 学习日矩阵（218 天） ── */
    const WEEKS = Math.ceil(N / 5);
    const dm = $('#ck-days');
    dm.style.setProperty('--cols', WEEKS);
    dm.innerHTML = plan.days.map((d, i) =>
      `<button type="button" class="cell" data-day="${i + 1}" aria-label="Day ${i + 1}"></button>`).join('');
    const axis = $('#ck-days-axis');
    axis.style.setProperty('--cols', WEEKS);
    let lastMark = -9, lastPart = -1;
    axis.innerHTML = plan.days.reduce((h, d, i) => {
      const w = Math.floor(i / 5);
      if (i % 5 === 0 && d.pn !== lastPart) {
        lastPart = d.pn;
        if (w - lastMark >= 2) { h += `<span style="--w:${w}">P${pad(d.pn)}</span>`; lastMark = w; }
      }
      return h;
    }, '');

    /* ── 2. 日期热力图（真实日历，最近 53 周） ── */
    const hm = $('#ck-cal');
    const now = new Date(); now.setHours(0, 0, 0, 0);
    const monday = new Date(now); monday.setDate(now.getDate() - ((now.getDay() + 6) % 7) - 52 * 7);
    const calDays = [];
    for (let i = 0; i < 53 * 7; i++) { const d = new Date(monday); d.setDate(monday.getDate() + i); calDays.push(iso(d)); }
    hm.innerHTML = calDays.map(s => `<i class="cell" data-date="${s}"></i>`).join('');
    const months = $('#ck-cal-months');
    months.innerHTML = calDays.filter((s, i) => i % 7 === 0 && (i === 0 || s.slice(5, 7) !== calDays[i - 7].slice(5, 7)))
      .map(s => `<span style="--w:${calDays.indexOf(s) / 7}">${+s.slice(5, 7)}月</span>`).join('');

    /* ── 3. 知识点点阵（按 Part → 章 → 点） ── */
    const pm = $('#ck-points');
    pm.innerHTML = plan.parts.map(p => `
      <details class="pgroup" data-part="${p.no}">
        <summary><span class="idx">P${pad(p.no)}</span><span class="pname">${esc(p.title)}</span>
          <span class="pbar"><i></i></span><span class="meta" data-pcount></span></summary>
        <div class="crow-list">${p.chapters.map(c => `
          <div class="crow"><a class="clabel${c.new ? ' new' : ''}" href="${BASE}/book/${c.slug}/" title="${esc(c.title)}">${c.id}</a>
            <div class="dots">${c.pts.map(id => `<i class="dot${wr.has(id) ? ' wr' : ''}" data-id="${id}"></i>`).join('')}</div></div>`).join('')}
        </div>
      </details>`).join('');

    /* ── 渲染：所有视图根据 done 刷新 ── */
    const cells = $$('.cell', dm), dots = $$('.dot', pm);
    function refresh() {
      const cd = curDay(), studyToday = todayIsStudy();
      const byDate = {};
      let total = 0;
      Object.entries(done).forEach(([id, v]) => {
        if (!pts[id]) return;
        total++;
        if (typeof v === 'string') byDate[v] = (byDate[v] || 0) + 1;
      });
      const orphans = Object.keys(done).filter(id => !pts[id]).length;

      cells.forEach(el => {
        const n = +el.dataset.day, p = dayPct(n);
        el.className = `cell l${level(p)}`
          + (cd && n === cd && studyToday ? ' today' : '')
          + (n === sel ? ' sel' : '')
          + (cd && n < cd && p < 1 ? ' late' : '');
        const part = plan.days[n - 1].pn;
        el.title = `Day ${n} · P${pad(part)} · ${Math.round(p * 100)}%`;
      });
      $$('.cell', hm).forEach(el => {
        const n = byDate[el.dataset.date] || 0, avg = TOTAL / N;
        const l = n === 0 ? 0 : n < avg * .34 ? 1 : n < avg * .67 ? 2 : n < avg ? 3 : 4;
        el.className = `cell l${l}` + (el.dataset.date > TODAY ? ' future' : '') + (el.dataset.date === TODAY ? ' today' : '');
        el.title = `${el.dataset.date} 周${WD[parse(el.dataset.date).getDay()]} · ${n} 点`;
      });
      const curIds = new Set(sel ? dayIds[sel - 1] : []);
      dots.forEach(el => {
        const id = el.dataset.id, d = pts[id].day;
        el.className = 'dot' + (isDone(id) ? ' on' : '') + (curIds.has(id) ? ' cur' : '')
          + (!isDone(id) && cd && d < cd ? ' late' : '');
      });
      $$('.pgroup', pm).forEach(g => {
        const p = plan.parts.find(x => x.no === +g.dataset.part);
        const ids = p.chapters.flatMap(c => c.pts), n = ids.filter(isDone).length;
        $('.pbar i', g).style.width = (ids.length ? n * 100 / ids.length : 0) + '%';
        $('[data-pcount]', g).textContent = `${n}/${ids.length}`;
      });

      /* 统计 */
      const daysDone = Array.from({ length: N }, (_, i) => dayPct(i + 1)).filter(p => p === 1).length;
      // streak：从今天（若尚未打卡则从昨天）向前，周末不打断
      let streak = 0;
      const d = new Date(now);
      for (let guard = 0; guard < 4000; guard++, d.setDate(d.getDate() - 1)) {
        if (isWeekend(d)) { if (byDate[iso(d)]) streak++; continue; }
        if (byDate[iso(d)]) streak++;
        else if (iso(d) === TODAY) continue;
        else break;
      }
      const planned = cd ? dayIds.slice(0, studyToday ? cd - 1 : cd).flat().length : 0;
      const behind = planned - dayIds.slice(0, studyToday ? cd - 1 : cd).flat().filter(isDone).length;
      const stat = (k, v, sub) => `<div class="stat"><b>${v}</b><span>${k}${sub ? `<em>${sub}</em>` : ''}</span></div>`;
      $('#ck-stats').innerHTML =
        stat('知识点', `${total}<small>/${TOTAL}</small>`, `${(total * 100 / TOTAL).toFixed(1)}%`) +
        stat('学习日', `${daysDone}<small>/${N}</small>`, cd ? `今天 Day ${cd}${studyToday ? '' : '（周末）'}` : '未设置开始日') +
        stat('连续打卡', `${streak}<small> 天</small>`, '周末不打断') +
        stat(behind > 0 ? '落后计划' : '对账计划', behind > 0 ? `${behind}<small> 点</small>` : (cd ? '✓' : '—'), cd ? (behind > 0 ? '昨天及以前未完成' : '昨天及以前已全部完成') : '设置开始日后对账');
      const od = $('#ck-orphans');
      od.hidden = !orphans;
      if (orphans) $('#ck-orphans-n').textContent = orphans;

      // 导航小圆点：今天有任务未完成
      renderPanel(true);
    }

    /* ── 当日面板 ── */
    const panel = $('#ck-panel');
    function renderPanel(soft) {
      if (!sel) { panel.innerHTML = ''; return; }
      const d = plan.days[sel - 1], ids = dayIds[sel - 1];
      const n = ids.filter(isDone).length, p = n / ids.length;
      const dt = start ? dateOfDay(start, sel) : null;
      const cd = curDay();
      const tag = dt ? `${iso(dt)} 周${WD[dt.getDay()]}` : '开始日未设置';
      const state = dt ? (iso(dt) === TODAY ? '今天' : iso(dt) < TODAY ? '已过' : '未来') : '';
      const sig = sel + ':' + start + ':' + TODAY + ':' + ids.map(id => (isDone(id) ? 1 : 0)).join('');
      if (soft && panel.dataset.sig === sig) return;
      panel.dataset.sig = sig;
      panel.innerHTML = `
        <header class="dp-head">
          <div><h3>Day ${sel} <span class="muted">· W${Math.ceil(sel / 5)}-${(sel - 1) % 5 + 1} · P${pad(d.pn)}</span></h3>
            <div class="muted small">${tag}${state ? ` · ${state}` : ''} · ${ids.length} 点 · ${d.m} min · <b>${Math.round(p * 100)}%</b></div></div>
          <div class="dp-actions">
            <button class="btn-ghost" data-nav="-1" type="button" ${sel <= 1 ? 'disabled' : ''}>◀</button>
            <button class="btn-ghost" data-nav="1" type="button" ${sel >= N ? 'disabled' : ''}>▶</button>
            ${cd && cd !== sel ? `<button class="btn-ghost" data-goto="${cd}" type="button">回到今天</button>` : ''}
            <button class="btn" data-all type="button">${n === ids.length ? '✓ 已打卡' : '打卡：全部完成'}</button>
            ${n ? '<button class="btn-ghost danger" data-none type="button">撤销</button>' : ''}
          </div>
        </header>
        <div class="progress"><i style="width:${p * 100}%"></i></div>
        ${d.items.map(it => `
          <section class="dp-item">
            <h4><a class="chip" href="${BASE}/book/${it.w ? `${it.s}/s${it.si}/` : `${it.s}/#s-${it.si}`}" title="${it.w ? '阅读本节' : '本节正文待撰写，查看大纲'}">${it.c}.${it.si}${it.w ? ' ✎' : ''}</a> ${esc(it.t)} <span class="muted">› ${esc(it.st)}</span></h4>
            <ul class="points">${it.p.map(([id, t, m, k], i) => `
              <li>${it.w
                ? `<input type="checkbox" data-id="${id}" ${isDone(id) ? 'checked' : ''} aria-label="标记完成"><a class="pt" href="${BASE}/book/${it.s}/s${it.si}/#n${pad(k)}"><span class="n">${pad(k)}</span>${esc(t)}</a>`
                : `<label><input type="checkbox" data-id="${id}" ${isDone(id) ? 'checked' : ''}><span class="pt"><span class="n">${pad(k)}</span>${esc(t)}</span></label>`}
                <span class="min">${typeof done[id] === 'string' ? done[id].slice(5) + ' · ' : ''}${m}m</span></li>`).join('')}
            </ul>
          </section>`).join('')}
        ${d.labs.length ? `<section class="dp-item lab"><h4><span class="chip alt">LAB</span> ${plan.days[sel - 1].labs.length > 1 ? '本日实验' : '动手实验'}</h4>
          ${d.labs.map(([c, t]) => `<p><b>${c}</b> ${esc(t)}</p>`).join('')}</section>` : `<section class="dp-item lab"><h4><span class="chip alt">LAB</span> 复盘</h4>
          <p class="muted">60 分钟：用自己的话写 3 条小结；把卡住的概念用代码或推导验证一遍。</p></section>`}`;
    }

    function setDone(ids, on) {
      ids.forEach(id => { on ? (done[id] = TODAY) : delete done[id]; });
      save(); refresh();
    }
    function select(n, scroll) {
      sel = Math.max(1, Math.min(N, n));
      refresh();
      if (scroll) $('#day-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
      history.replaceState(null, '', `#day-${sel}`);
    }

    panel.addEventListener('change', e => {
      const id = e.target.dataset.id; if (!id) return;
      done = load(); setDone([id], e.target.checked);
    });
    panel.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.nav) select(sel + +b.dataset.nav);
      else if (b.dataset.goto) select(+b.dataset.goto);
      else if ('all' in b.dataset) { done = load(); setDone(dayIds[sel - 1], true); }
      else if ('none' in b.dataset) { if (confirm(`撤销 Day ${sel} 的打卡？`)) { done = load(); setDone(dayIds[sel - 1], false); } }
    });
    dm.addEventListener('click', e => { const c = e.target.closest('.cell'); if (c) select(+c.dataset.day, true); });
    pm.addEventListener('click', e => {
      const dot = e.target.closest('.dot'); if (dot) select(pts[dot.dataset.id].day, true);
    });

    /* 悬浮提示（点阵悬停显示知识点原文） */
    const tip = $('#ck-tip');
    pm.addEventListener('mousemove', e => {
      const dot = e.target.closest('.dot');
      if (!dot) { tip.hidden = true; return; }
      const p = pts[dot.dataset.id];
      tip.innerHTML = `<b>${p.c}.${p.si}</b> ${esc(p.tt)} › ${esc(p.st)}<br>${esc(p.t)}<br><span class="muted">Day ${p.day} · ${p.m}m${isDone(dot.dataset.id) ? ' · ✓ ' + (typeof done[dot.dataset.id] === 'string' ? done[dot.dataset.id] : '') : ''}</span>`;
      tip.hidden = false;
      const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
      const y = e.clientY + 18 + tip.offsetHeight > innerHeight ? e.clientY - tip.offsetHeight - 12 : e.clientY + 18;
      tip.style.transform = `translate(${x}px,${y}px)`;
    });
    pm.addEventListener('mouseleave', () => (tip.hidden = true));

    $('#expand-all').addEventListener('click', e => {
      const ds = $$('.pgroup', pm), open = ds.some(d => !d.open);
      ds.forEach(d => (d.open = open)); e.target.textContent = open ? '全部折叠' : '全部展开';
    });

    /* ── 设置 / 备份 ── */
    const input = $('#start-date'), info = $('#start-info');
    input.value = start;
    const showInfo = () => {
      const cd = curDay();
      info.textContent = !start ? '设置后，页面会标出今天的任务，并按计划对账。周末不计入学习日。'
        : dayNumber(start) < 1 ? '开始日期在未来。'
        : dayNumber(start) > N ? '已超过计划的最后一天，恭喜！'
        : `今天是 Day ${cd}（W${Math.ceil(cd / 5)}）${todayIsStudy() ? '' : '，周末休息'}。`;
    };
    showInfo();
    $('#save-start').addEventListener('click', () => {
      if (!input.value) return;
      localStorage.setItem(START, start = input.value);
      showInfo(); sel = curDay() || 1; refresh();
    });
    $('#clear-start').addEventListener('click', () => {
      localStorage.removeItem(START); start = ''; input.value = ''; showInfo(); refresh();
    });
    $('#export').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify({ v: 1, start: localStorage.getItem(START), done: load() }, null, 1)], { type: 'application/json' });
      const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `llm-book-progress-${TODAY}.json` });
      a.click(); URL.revokeObjectURL(a.href);
    });
    $('#import').addEventListener('change', async e => {
      try {
        const data = JSON.parse(await e.target.files[0].text());
        if (!data.done) throw 0;
        done = { ...load(), ...data.done }; save();
        if (data.start) localStorage.setItem(START, start = data.start);
        input.value = start; showInfo(); refresh();
      } catch { alert('文件格式不正确'); }
      e.target.value = '';
    });
    $('#reset').addEventListener('click', () => {
      if (confirm('确定清空全部进度？此操作不可撤销（建议先导出）。')) { localStorage.removeItem(KEY); done = {}; refresh(); }
    });
    $('#ck-orphans-clear').addEventListener('click', () => {
      done = Object.fromEntries(Object.entries(load()).filter(([id]) => pts[id])); save(); refresh();
    });

    /* ── 初始选中 ── */
    const hash = location.hash.match(/^#day-(\d+)$/);
    const firstOpen = (() => { for (let i = 1; i <= N; i++) if (dayPct(i) < 1) return i; return N; })();
    sel = hash ? +hash[1] : (curDay() || firstOpen);
    sel = Math.max(1, Math.min(N, sel));
    const openPart = plan.days[sel - 1].pn;
    $$('.pgroup', pm).forEach(g => (g.open = +g.dataset.part === openPart));
    refresh();
    if (hash) setTimeout(() => $('#day-panel').scrollIntoView({ block: 'start' }), 60);

    window.addEventListener('hashchange', () => {
      const m = location.hash.match(/^#day-(\d+)$/);
      if (m && +m[1] !== sel) select(+m[1], true);
    });
    window.addEventListener('storage', e => { if (e.key === KEY) { done = load(); refresh(); } });
  }
})();
