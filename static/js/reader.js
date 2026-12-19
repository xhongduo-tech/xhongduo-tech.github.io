/* 全屏阅读器：把整本书当成一本真正的书来读。
 *   翻页模式：多栏排版成「页」，宽屏左右两页（摊开的书），窄屏单页；左右键 / 点击页边 / 滑动 = 翻页，带 3D 翻页动画
 *   滚动模式：上下滑动阅读，读完一节自动接下一节
 * 阅读顺序见 reader.json（每章 = 章首页 + 各小节）。内容直接取各页面的 HTML，不重复存一份。
 * 打开方式：任何带 [data-rd-open] 的元素，或网址里带 ?read=1。 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const getPref = key => { try { return localStorage.getItem(key); } catch { return null; } };
  const setPref = (key, value) => { try { localStorage.setItem(key, value); } catch { /* 本次阅读仍可使用 */ } };
  const K = { mode: 'xhd.reader.mode', scale: 'xhd.reader.scale' };
  const SCALES = [0.85, 0.95, 1, 1.1, 1.2, 1.35, 1.5];
  const TURN_MS = 680;
  const KATEX = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
  const MATH_OPTS = { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }], throwOnError: false, trust: true, strict: false };

  let M = null, MP = null;            // reader.json（M 是取回后的内容，MP 是取回中的 Promise）
  const manifest = () => (MP ||= fetch(`${BASE}/reader.json`).then(r => r.json()).then(j => { j.index = new Map(j.units.map((u, i) => [u.u, i])); return (M = j); }));
  const unitPath = () => { let p = location.pathname; if (BASE && p.startsWith(BASE)) p = p.slice(BASE.length); return p.endsWith('/') ? p : p + '/'; };

  /* ── 状态 ── */
  const S = {
    open: false, mode: getPref(K.mode) === 'scroll' ? 'scroll' : 'flip',
    scale: +getPref(K.scale) || 1,
    cur: null,            // { i, flow, cols, spread }
    g: null,              // 几何
    busy: false, origin: null, startI: -1, tocOpen: false,
  };
  let R = null, els = {};   // 阅读器 DOM

  /* ── 全书 PDF：部署时若已预先生成 /llm-book.pdf，就直接下载；否则走打印页 ── */
  let fullPdf = null;
  function upgradePdf(root = document) {
    fullPdf ||= fetch(`${BASE}/llm-book.pdf`, { method: 'HEAD' }).then(r => r.ok).catch(() => false);
    fullPdf.then(ok => {
      if (!ok) return;
      $$('[data-pdf-all]', root).forEach(a => { a.href = `${BASE}/llm-book.pdf`; a.setAttribute('download', 'LLM-全书.pdf'); a.removeAttribute('target'); a.title = '直接下载整本书的 PDF'; });
    });
  }
  upgradePdf();

  /* ── 外部资源：KaTeX / 交互组件，按需加载 ── */
  const loaded = {};
  const loadScript = src => (loaded[src] ||= new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = rej; document.head.append(s); }));
  async function until(fn, ms = 8000) { const t = Date.now(); while (!fn()) { if (Date.now() - t > ms) return false; await sleep(50); } return true; }
  async function ensureKatex() {
    if (window.renderMathInElement) return true;
    if (!$('script[src*="katex"]')) {
      if (!$('link[href*="katex"]')) document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: KATEX + 'katex.min.css' }));
      try { await loadScript(KATEX + 'katex.min.js'); await loadScript(KATEX + 'contrib/auto-render.min.js'); } catch { return false; }
    }
    return until(() => window.renderMathInElement);
  }
  async function ensureWidgets() {
    if (window.xhdEnhance) return true;
    if (!$('script[src*="widgets.js"]')) await loadScript(`${BASE}/static/js/widgets.js`).catch(() => {});
    return until(() => window.xhdEnhance, 4000);
  }

  /* ── 取一个「单元」（章首页 / 小节）的正文 ── */
  const cache = new Map();
  async function fetchUnit(i) {
    if (cache.has(i)) return cache.get(i);
    const u = M.units[i];
    const p = fetch(BASE + u.u).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }).then(html => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const art = doc.querySelector('article.page');
      if (!art) throw new Error('no article');
      $$('.crumbrow, .crumbs, .folio, .rd-tools', art).forEach(e => e.remove());
      return { html: art.outerHTML, math: !!doc.querySelector('link[href*="katex"]'), widgets: !!art.querySelector('.fig.widget') };
    });
    cache.set(i, p);
    p.catch(() => cache.delete(i));
    return p;
  }
  const prefetch = i => { if (M.units[i] && !cache.has(i)) fetchUnit(i).catch(() => {}); };

  /* 在幽灵容器里把单元渲染好：公式 → 组件 → 复制按钮 → 量出有几页 */
  async function prepare(i) {
    const d = await fetchUnit(i);
    const holder = document.createElement('div'); holder.innerHTML = d.html;
    const flow = holder.firstElementChild;
    flow.classList.add('rd-flow'); flow.dataset.unit = i;
    $$('.notes details.supplement > summary', flow).forEach((summary, j) => {
      if (!summary.id) summary.id = 'supplement-' + (j + 1);
    });
    els.ghost.replaceChildren(flow);
    if (d.math && await ensureKatex()) window.renderMathInElement(flow, MATH_OPTS);
    if (d.widgets && await ensureWidgets()) window.xhdEnhance(flow);
    window.xhdCopy?.(flow);
    window.xhdFigures?.(flow);
    if (document.fonts?.ready) await document.fonts.ready;
    const u = { i, flow, spread: 0, cols: 1 };
    if (S.mode === 'flip') u.cols = countCols(flow);
    return u;
  }

  /* ── 几何：一页多大、一屏几页 ── */
  function geometry() {
    const W = els.main.clientWidth, H = els.main.clientHeight;
    const n = W >= 900 && W / H > 1.1 ? 2 : 1;
    const full = n === 1 && W < 700;                       // 手机：纸张铺满
    const Hb = Math.floor(full ? H : Math.min(H - 28, 1000));
    const Wp = Math.floor(full ? W : Math.min(n === 2 ? (W - 144) / 2 : W - 112, Hb * 0.78, 760));
    const px = clamp(Math.round(Wp * 0.085), 20, 58), pt = 44, pb = 46;
    const cw = Wp - 2 * px, G = 2 * px, Hc = Hb - pt - pb;
    return { n, Wp, Wb: n * Wp, Hb, px, pt, cw, G, Hc, vw: n * cw + (n - 1) * G, step: cw + G };
  }
  function applyGeometry() {
    const g = S.g = geometry();
    const st = R.style;
    for (const [k, v] of Object.entries({ Wp: g.Wp, Wb: g.Wb, Hb: g.Hb, px: g.px, pt: g.pt, cw: g.cw, G: g.G, Hc: g.Hc, vw: g.vw })) st.setProperty('--' + k, v + 'px');
    R.dataset.n = g.n;
    // 正文字号随「一页有多高」自动放大缩小：大屏不再显得稀疏，小屏不会挤；用户的 A−/A+ 在此基础上再缩放
    const base = clamp(Math.round(g.Hb / 50 * 2) / 2, 15, 21);
    document.documentElement.style.setProperty('--rd-base', base);
    document.documentElement.style.setProperty('--rd-scale', S.scale);
  }
  // 仅在缩小不超过 15% 就能放回前一页时调整静态插图，保留图注字号。
  function fitFigures(flow) {
    const figures = $$('.notes .fig:not(.widget) > svg', flow);
    for (const svg of figures) svg.style.removeProperty('--fit-height');
    const top = flow.getBoundingClientRect().top;
    for (const svg of figures) {
      const fig = svg.parentElement;
      const prev = fig.previousElementSibling;
      if (!prev || !prev.matches('p, ul, ol')) continue;
      const rect = fig.getBoundingClientRect();
      if (!rect.height || rect.top > top + 2) continue;
      const last = Array.from(prev.getClientRects()).pop();
      if (!last || last.left >= rect.left) continue;
      const gap = parseFloat(getComputedStyle(fig).marginTop);
      const excess = last.bottom - top + gap + rect.height - S.g.Hc + 4;
      const height = svg.getBoundingClientRect().height;
      if (excess > 0 && excess < height * .15) svg.style.setProperty('--fit-height', (height - excess) + 'px');
    }
  }
  const countCols = flow => {
    if (S.g) fitFigures(flow);
    const { cw, G, step } = S.g || geometry();
    return Math.max(1, Math.round((flow.scrollWidth + G) / step));
  };
  const spreadsOf = u => Math.ceil(u.cols / S.g.n);
  const colOf = (flow, el) => {
    const fr = flow.getBoundingClientRect(), r = el.getBoundingClientRect();
    return Math.max(0, Math.floor((r.left - fr.left + 2) / S.g.step));
  };

  /* ── 显示：把某个单元放进舞台 ── */
  const setX = (flow, spread) => { flow.style.transform = `translateX(${-spread * S.g.n * S.g.step}px)`; };
  function mount(u, spread) {
    S.cur = u;
    if (S.mode === 'scroll') { els.sheet.replaceChildren(u.flow); u.flow.style.transform = ''; }
    else { els.view.replaceChildren(u.flow); u.spread = clamp(spread, 0, spreadsOf(u) - 1); setX(u.flow, u.spread); }
    paint();
  }
  const unit = () => M.units[S.cur.i];

  /* 标题 / 页码 / 进度 / 书签 */
  function paint() {
    const u = unit(), c = S.cur, g = S.g;
    els.title.innerHTML = '';
    els.title.append(Object.assign(document.createElement('b'), { textContent: u.t }));
    document.title = `${u.t} · 阅读`;
    const nm = Math.max(1, M.units.length - 1);
    let frac, label;
    if (S.mode === 'flip') {
      const a = c.spread * g.n + 1, b = Math.min(a + g.n - 1, c.cols);
      label = `第 ${a}${b > a ? '–' + b : ''} / ${c.cols} 页`;
      els.runL.textContent = '《LLM 全书》'; els.runR.textContent = u.t;
      els.folL.textContent = a; els.folR.textContent = g.n === 2 && a + 1 <= c.cols ? a + 1 : '';
      frac = c.cols > 1 ? (c.spread * g.n) / Math.max(1, c.cols - g.n) : 1;
    } else {
      const sc = els.scroll; frac = sc.scrollHeight > sc.clientHeight ? sc.scrollTop / (sc.scrollHeight - sc.clientHeight) : 0;
      label = `${Math.round(frac * 100)}%`;
    }
    els.pos.textContent = label;
    els.prog.style.width = `${(clamp((c.i + clamp(frac, 0, 1)) / M.units.length, 0, 1) * 100).toFixed(2)}%`;
    els.prevBtn.disabled = c.i === 0 && (S.mode === 'scroll' || c.spread === 0);
    els.nextBtn.disabled = c.i === M.units.length - 1 && (S.mode === 'scroll' || c.spread >= spreadsOf(c) - 1);
    $$('.rd-toc a', R).forEach(a => a.classList.toggle('cur', +a.dataset.i === c.i));
    // PDF 链接：本节 / 本章
    const ch = u.c, sl = u.u.replace(/^\/book\/|\/$/g, '');
    els.pdfSec.href = `${BASE}/book/pdf/?${u.k === 's' ? 's=' + sl : 'c=' + ch}`;
    els.pdfSec.textContent = u.k === 's' ? '本节 PDF' : '本章 PDF';
    els.pdfCh.href = `${BASE}/book/pdf/?c=${ch}`;
  }
  function remember() {
    const u = unit(), slug = u.u.replace(/^\/book\/|\/$/g, '');
    setPref('xhd.last', JSON.stringify({ slug, t: u.t, at: Date.now() }));
    try { history.replaceState(history.state, '', BASE + u.u + '?read=1'); } catch { /* file:// 等 */ }   // 刷新页面会回到阅读器
  }

  async function show(i, { spread = 0, last = false, hash = '' } = {}) {
    S.busy = true; R.classList.add('loading');
    try {
      const u = await prepare(i);
      mount(u, 0);
      if (S.mode === 'flip') { u.spread = last ? spreadsOf(u) - 1 : clamp(spread, 0, spreadsOf(u) - 1); setX(u.flow, u.spread); }
      else els.scroll.scrollTop = 0;
      paint(); remember();
      if (hash) jump(hash);
      watch(u);
      prefetch(i + 1); prefetch(i - 1);
    } catch (e) {
      console.error(e);
      els.view.replaceChildren(Object.assign(document.createElement('p'), { className: 'rd-err', textContent: '这一页没有加载成功，检查网络后按 → 重试。' }));
    } finally { S.busy = false; R.classList.remove('loading'); }
  }

  /* ── 翻页：3D 书页 ── */
  function blankFace() { const f = document.createElement('div'); f.className = 'rd-face'; f.innerHTML = '<i class="shade"></i>'; return f; }
  function face(flow, col, side, label) {
    const f = blankFace(); f.dataset.side = side;
    if (!flow || col < 0 || col >= (flow.__cols || 1)) return f;
    const v = document.createElement('div'); v.className = 'rd-fv';
    const c = flow.cloneNode(true);
    c.removeAttribute('data-unit'); c.setAttribute('aria-hidden', 'true'); c.inert = true;
    $$('[id]', c).forEach(e => e.removeAttribute('id'));
    $$('.fig.armed', c).forEach(e => e.classList.add('playing'));
    c.style.transform = `translateX(${-col * S.g.step}px)`;
    v.append(c);
    const n = document.createElement('span'); n.className = 'rd-ff'; n.textContent = col + 1;
    f.prepend(v); f.append(n);
    return f;
  }
  const hasPage = (u, col) => col >= 0 && col < u.cols;

  async function turn(dir) {
    if (S.busy || !S.open) return;
    if (S.mode === 'scroll') return jumpUnit(dir);
    const g = S.g, c = S.cur, total = spreadsOf(c);
    let dst;   // { u, spread }
    S.busy = true;
    try {
      if (dir > 0 && c.spread < total - 1) dst = { u: c, spread: c.spread + 1 };
      else if (dir < 0 && c.spread > 0) dst = { u: c, spread: c.spread - 1 };
      else {
        const j = c.i + dir; if (j < 0 || j >= M.units.length) { S.busy = false; return bump(dir); }
        R.classList.add('loading');
        const u = await prepare(j); u.cols = countCols(u.flow);
        R.classList.remove('loading');
        dst = { u, spread: dir > 0 ? 0 : spreadsOf(u) - 1 };
      }
      c.flow.__cols = c.cols; dst.u.flow.__cols = dst.u.cols;
      const n = g.n, sA = c.spread, sB = dst.spread;
      if (!reduced) await animate(dir, n, c, sA, dst.u, sB);
      // 提交
      if (dst.u !== c) { mount(dst.u, sB); dst.u.spread = sB; setX(dst.u.flow, sB); watch(dst.u); remember(); prefetch(dst.u.i + dir); }
      else { c.spread = sB; setX(c.flow, sB); }
      els.anim.replaceChildren();
      paint();
    } catch (e) { console.error(e); els.anim.replaceChildren(); }
    S.busy = false; R.classList.remove('loading');
  }

  function bump(dir) {   // 到头了：书页轻轻弹一下
    els.book.animate([{ transform: 'translateX(0)' }, { transform: `translateX(${dir > 0 ? -14 : 14}px)` }, { transform: 'translateX(0)' }], { duration: 260, easing: 'ease-out' });
  }

  async function animate(dir, n, A, sA, B, sB) {
    const g = S.g, an = els.anim;
    const col = (u, s, k) => s * n + k;
    const mk = (cls, ...kids) => { const d = document.createElement('div'); d.className = cls; d.append(...kids); return d; };
    let leaf, under = null, shadeFront, shadeBack, shadeUnder;
    if (n === 2) {
      if (dir > 0) {
        under = mk('rd-under r', face(B.flow, col(B, sB, 1), 'r'));
        const front = face(A.flow, col(A, sA, 1), 'r'), back = face(B.flow, col(B, sB, 0), 'l');
        back.classList.add('back'); leaf = mk('rd-leaf r', front, back);
        leaf.keyframes = [{ transform: 'rotateY(0deg)' }, { transform: 'rotateY(-180deg)' }];
      } else {
        under = mk('rd-under l', face(B.flow, col(B, sB, 0), 'l'));
        const front = face(A.flow, col(A, sA, 0), 'l'), back = face(B.flow, col(B, sB, 1), 'r');
        back.classList.add('back'); leaf = mk('rd-leaf l', front, back);
        leaf.keyframes = [{ transform: 'rotateY(0deg)' }, { transform: 'rotateY(180deg)' }];
      }
    } else {
      if (dir > 0) {
        under = mk('rd-under s', face(B.flow, col(B, sB, 0), 's'));
        const front = face(A.flow, col(A, sA, 0), 's'), back = blankFace(); back.classList.add('back');
        leaf = mk('rd-leaf s', front, back);
        leaf.keyframes = [{ transform: 'rotateY(0deg)' }, { transform: 'rotateY(-180deg)' }];
      } else {
        const front = face(B.flow, col(B, sB, 0), 's'), back = blankFace(); back.classList.add('back');
        leaf = mk('rd-leaf s', front, back);
        leaf.keyframes = [{ transform: 'rotateY(-180deg)' }, { transform: 'rotateY(0deg)' }];
      }
    }
    if (under) an.append(under);
    an.append(leaf);
    const anims = [leaf.animate(leaf.keyframes, { duration: TURN_MS, easing: 'cubic-bezier(.5,.05,.2,1)', fill: 'forwards' })];
    const sh = (el, kf) => el && anims.push(el.animate(kf, { duration: TURN_MS, easing: 'ease-in-out', fill: 'forwards' }));
    const fwd = leaf.keyframes[0].transform === 'rotateY(0deg)';
    sh($('.rd-face:not(.back) .shade', leaf), fwd ? [{ opacity: 0 }, { opacity: .55 }] : [{ opacity: .55 }, { opacity: 0 }]);
    sh($('.rd-face.back .shade', leaf), fwd ? [{ opacity: .55 }, { opacity: 0 }] : [{ opacity: 0 }, { opacity: .55 }]);
    if (under) sh($('.shade', under), dir > 0 || n === 1 ? [{ opacity: .5 }, { opacity: 0 }] : [{ opacity: .5 }, { opacity: 0 }]);
    await Promise.all(anims.map(a => a.finished.catch(() => {})));
  }

  /* 单元之间（滚动模式 / 目录跳转） */
  function jumpUnit(dir) {
    const j = S.cur.i + dir;
    if (j < 0 || j >= M.units.length) return;
    return show(j);
  }
  function jumpTo(i, opts) { closeToc(); return show(i, opts); }

  /* 锚点 / 页内跳转（#n03、#标题） */
  function jump(hash) {
    const id = decodeURIComponent((hash || '').replace(/^#/, '')); if (!id) return;
    const el = [...S.cur.flow.querySelectorAll('[id]')].find(e => e.id === id);
    if (!el) return;
    for (let parent = el.parentElement; parent && parent !== S.cur.flow; parent = parent.parentElement) {
      if (parent.matches('details:not([open])')) {
        parent.open = true;
        parent.addEventListener('toggle', () => relayout(false, el), { once: true });
      }
    }
    if (S.mode === 'flip') goSpread(Math.floor(colOf(S.cur.flow, el) / S.g.n));
    else el.scrollIntoView({ block: 'start' });
  }
  function goSpread(s) {
    const c = S.cur; c.spread = clamp(s, 0, spreadsOf(c) - 1); setX(c.flow, c.spread); paint();
  }

  /* 内容变了（展开「深入」、组件重绘、字号 / 窗口变化）：重新数页，保住当前阅读位置 */
  let mo = null, moTimer = 0;
  function watch(u) {
    mo?.disconnect();
    mo = new MutationObserver(() => { cancelAnimationFrame(moTimer); moTimer = requestAnimationFrame(() => relayout(false)); });
    mo.observe(u.flow, { childList: true, subtree: true, characterData: true });
    // 插入带 open 的正文也会异步触发 toggle。只有读者改变展开状态才重新定位。
    const states = new Map($$('details', u.flow).map(d => [d, d.open]));
    u.flow.addEventListener('toggle', ({ target }) => {
      if (states.get(target) === target.open) return;
      states.set(target, target.open);
      relayout(false, target);
    }, true);
  }
  function anchor() {
    const c = S.cur; if (!c || S.mode !== 'flip') return null;
    const lo = c.spread * S.g.step * S.g.n - 2, fr = c.flow.getBoundingClientRect();
    for (const el of c.flow.querySelectorAll('h1,h2,h3,p,li,figure,pre,table,summary')) {
      const r = el.getBoundingClientRect();
      if (r.width && (r.left - fr.left >= lo || r.right - fr.left > lo + 12)) return el;   // 从这一页开始的，或从前一页延续到这一页的
    }
    return null;
  }
  function relayout(geomChanged, focusEl) {
    const c = S.cur; if (!c || !S.open || S.busy) return;
    if (S.mode === 'scroll') { if (geomChanged) applyGeometry(); paint(); return; }
    const a = focusEl || (geomChanged ? anchor() : null);
    if (geomChanged) {
      applyGeometry();
      c.flow.style.transform = 'none';
    }
    c.cols = countCols(c.flow);
    const s = a && c.flow.contains(a) ? Math.floor(colOf(c.flow, a) / S.g.n) : c.spread;
    c.spread = clamp(s, 0, spreadsOf(c) - 1); setX(c.flow, c.spread);
    paint();
  }

  /* ── 模式 / 字号 / 主题 ── */
  async function setMode(m) {
    if (m === S.mode) return;
    const a = S.mode === 'flip' ? anchor() : $$('h1,h2,h3,p,li,figure,pre', S.cur.flow).find(e => e.getBoundingClientRect().top >= els.scroll.getBoundingClientRect().top - 4);
    S.mode = m; setPref(K.mode, m); R.dataset.mode = m;
    $$('.rd-seg button', R).forEach(b => b.classList.toggle('on', b.dataset.mode === m));
    const c = S.cur;
    if (m === 'scroll') {
      els.sheet.replaceChildren(c.flow); c.flow.style.transform = '';
      await sleep(30);
      a ? a.scrollIntoView({ block: 'start' }) : (els.scroll.scrollTop = 0);
    } else {
      applyGeometry();
      els.view.replaceChildren(c.flow);
      c.cols = countCols(c.flow);
      c.spread = a ? Math.floor(colOf(c.flow, a) / S.g.n) : 0;
      c.spread = clamp(c.spread, 0, spreadsOf(c) - 1); setX(c.flow, c.spread);
    }
    paint();
  }
  function setScale(delta) {
    const i = clamp(SCALES.findIndex(v => Math.abs(v - S.scale) < .01) + delta, 0, SCALES.length - 1);
    S.scale = SCALES[i]; setPref(K.scale, S.scale);
    document.documentElement.style.setProperty('--rd-scale', S.scale);
    requestAnimationFrame(() => relayout(true));
  }
  function toggleTheme() {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t; setPref('xhd.theme', t);
  }
  const toggleFull = () => {
    if (document.fullscreenElement) document.exitFullscreen?.();
    else R.requestFullscreen?.().catch(() => {});
  };

  /* ── 目录抽屉 ── */
  function buildToc() {
    const cur = S.cur ? unit().c : '';
    let h = '';
    let volume;
    for (const p of M.parts) {
      if (p.v !== volume) {
        volume = p.v;
        const v = M.volumes[volume - 1];
        h += `<div class="volume-head">${v.label}　${v.title}</div>`;
      }
      h += `<div class="rd-tp"><span>${p.r}</span> ${p.t}</div>`;
      for (const ch of p.ch) {
        const open = ch.s === cur;
        h += `<a class="rd-tc${open ? ' open' : ''}" href="${BASE}${M.units[ch.i].u}" data-i="${ch.i}"><span>${ch.id}</span>${ch.t}<em>${ch.n} 节</em></a>`;
        if (open) for (let k = 1; k <= ch.n; k++) {
          const u = M.units[ch.i + k];
          h += `<a class="rd-ts${u.w ? '' : ' todo'}" href="${BASE}${u.u}" data-i="${ch.i + k}">${u.t}${u.w ? '' : '<i>待撰写</i>'}</a>`;
        }
      }
    }
    els.toc.innerHTML = h;
    const active = $('.rd-ts[data-i="' + S.cur.i + '"]', els.toc);
    if (!active) return;
    active.classList.add('cur');
    const entries = document.createDocumentFragment();
    for (const title of $$('.notes h2[id], .notes details.supplement > summary', S.cur.flow)) {
      const link = document.createElement('a');
      link.className = 'rd-ts rd-subhead';
      link.href = active.href + '#' + encodeURIComponent(title.id);
      link.textContent = title.textContent.replace(/#$/, '').trim();
      entries.append(link);
    }
    active.after(entries);
  }
  function openToc() {
    buildToc(); S.tocOpen = true; els.toc.classList.add('open');
    $('.rd-tc.open, .rd-ts[data-i="' + S.cur.i + '"]', els.toc)?.scrollIntoView({ block: 'center' });
  }
  function closeToc() { S.tocOpen = false; els.toc?.classList.remove('open'); }

  /* ── DOM ── */
  function build() {
    R = document.createElement('div');
    R.id = 'reader'; R.className = 'rd'; R.hidden = true; R.tabIndex = -1; R.dataset.mode = S.mode;
    R.setAttribute('role', 'dialog'); R.setAttribute('aria-modal', 'true'); R.setAttribute('aria-label', '阅读器');
    R.innerHTML = `
      <header class="rd-bar">
        <button type="button" class="btn-ghost" data-a="close" title="退出阅读器 (Esc)">✕ <span class="hide-sm">退出</span></button>
        <button type="button" class="btn-ghost" data-a="toc" title="目录">☰ <span class="hide-sm">目录</span></button>
        <div class="rd-title"></div>
        <div class="rd-seg" role="group" aria-label="阅读方式">
          <button type="button" data-mode="flip" title="左右翻页">翻页</button><button type="button" data-mode="scroll" title="上下滚动">滚动</button>
        </div>
        <button type="button" class="btn-ghost" data-a="fs-" title="缩小字号">A−</button>
        <button type="button" class="btn-ghost" data-a="fs+" title="放大字号">A+</button>
        <button type="button" class="btn-ghost" data-a="theme" title="明暗主题">◐</button>
        <details class="rd-pdf"><summary class="btn-ghost" title="下载 PDF">↓ PDF</summary>
          <div class="rd-menu"><a data-pdf="sec" href="#" target="_blank" rel="noopener">本节</a><a data-pdf="ch" href="#" target="_blank" rel="noopener">本章</a><a data-pdf="all" data-pdf-all href="${BASE}/book/pdf/?all=1" target="_blank" rel="noopener">全书</a></div>
        </details>
        <button type="button" class="btn-ghost" data-a="full" title="浏览器全屏 (F)">⛶</button>
      </header>
      <div class="rd-main">
        <div class="rd-flip">
          <button type="button" class="rd-nav prev" data-a="prev" aria-label="上一页" title="上一页 (←)">‹</button>
          <div class="rd-book">
            <div class="rd-papers"><i class="rd-paper l"></i><i class="rd-paper r"></i></div>
            <div class="rd-runs"><span class="l"></span><span class="r"></span></div>
            <div class="rd-view"></div>
            <div class="rd-view ghost" aria-hidden="true"></div>
            <div class="rd-folios"><span class="l"></span><span class="r"></span></div>
            <div class="rd-hit l" data-a="prev"></div><div class="rd-hit r" data-a="next"></div>
            <div class="rd-anim" aria-hidden="true"></div>
          </div>
          <button type="button" class="rd-nav next" data-a="next" aria-label="下一页" title="下一页 (→)">›</button>
        </div>
        <div class="rd-scroll" tabindex="0"><div class="rd-sheet"></div>
          <nav class="rd-endnav"><button type="button" class="btn-ghost" data-a="prev">← 上一节</button><button type="button" class="btn-ghost" data-a="next">下一节 →</button></nav>
        </div>
        <div class="rd-loadmsg">加载中…</div>
        <aside class="rd-toc" aria-label="目录"></aside>
      </div>
      <footer class="rd-foot"><div class="rd-prog"><i></i></div><span class="rd-pos"></span><span class="rd-keys hide-sm">← → 翻页 · Esc 退出 · F 全屏</span></footer>`;
    document.body.append(R);
    const q = s => $(s, R);
    els = {
      main: q('.rd-main'), book: q('.rd-book'), view: q('.rd-view:not(.ghost)'), ghost: q('.rd-view.ghost'), anim: q('.rd-anim'),
      scroll: q('.rd-scroll'), sheet: q('.rd-sheet'), toc: q('.rd-toc'), title: q('.rd-title'), pos: q('.rd-pos'), prog: q('.rd-prog i'),
      runL: q('.rd-runs .l'), runR: q('.rd-runs .r'), folL: q('.rd-folios .l'), folR: q('.rd-folios .r'),
      prevBtn: q('.rd-nav.prev'), nextBtn: q('.rd-nav.next'), pdfSec: q('[data-pdf=sec]'), pdfCh: q('[data-pdf=ch]'),
    };
    if (!R.requestFullscreen) q('[data-a=full]').hidden = true;
    upgradePdf(R);
    $$('.rd-seg button', R).forEach(b => b.classList.toggle('on', b.dataset.mode === S.mode));

    R.addEventListener('click', e => {
      const t = e.target.closest('[data-a], [data-mode], .rd-toc a');
      if (!t) { if (S.tocOpen && !e.target.closest('.rd-toc')) closeToc(); return; }
      if (t.matches('.rd-toc a')) {
        e.preventDefault();
        if (t.hash) { closeToc(); jump(t.hash); }
        else jumpTo(+t.dataset.i);
        return;
      }
      if (t.dataset.mode) return setMode(t.dataset.mode);
      ({
        close, toc: () => (S.tocOpen ? closeToc() : openToc()), prev: () => turn(-1), next: () => turn(1),
        'fs+': () => setScale(1), 'fs-': () => setScale(-1), theme: toggleTheme, full: toggleFull,
      })[t.dataset.a]?.();
    });
    // 书里的站内链接（#n03、别的小节）
    R.addEventListener('click', e => {
      const a = e.target.closest('.rd-flow a[href]'); if (!a) return;
      const href = a.getAttribute('href');
      if (href.startsWith('#')) { e.preventDefault(); jump(href); return; }
      try {
        const u = new URL(a.href, location.href);
        if (u.origin === location.origin) {
          let p = u.pathname; if (BASE && p.startsWith(BASE)) p = p.slice(BASE.length); if (!p.endsWith('/')) p += '/';
          const i = M.index.get(p);
          if (i != null) { e.preventDefault(); show(i, { hash: u.hash }); }
        }
      } catch { /* 忽略 */ }
    });
    els.scroll.addEventListener('scroll', () => { if (S.cur) paint(); }, { passive: true });
    // 触摸 / 鼠标拖拽翻页
    let sx = 0, sy = 0, sid = null, st = 0;
    els.book.addEventListener('pointerdown', e => {
      if (e.pointerType === 'mouse' || e.target.closest('input,select,button,a,summary,pre,.math-display,.katex-display,.w-mount,svg.wsvg')) { sid = null; return; }
      sid = e.pointerId; sx = e.clientX; sy = e.clientY; st = Date.now();
    });
    els.book.addEventListener('pointerup', e => {
      if (sid !== e.pointerId) return; sid = null;
      const dx = e.clientX - sx, dy = e.clientY - sy;
      if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.4 && Date.now() - st < 900) turn(dx < 0 ? 1 : -1);
    });
    els.book.addEventListener('pointercancel', () => { sid = null; });
    // 窗口大小
    let rt = 0;
    addEventListener('resize', () => { if (!S.open) return; clearTimeout(rt); rt = setTimeout(() => relayout(true), 120); });
    document.addEventListener('fullscreenchange', () => { R.classList.toggle('is-full', document.fullscreenElement === R); if (S.open) setTimeout(() => relayout(true), 80); });
    document.fonts?.addEventListener?.('loadingdone', () => { if (S.open) relayout(false); });
    // 菜单点击后收起
    $('.rd-pdf', R).addEventListener('click', e => { if (e.target.closest('a')) $('.rd-pdf', R).open = false; });
  }

  /* ── 键盘 ── */
  addEventListener('keydown', e => {
    if (!S.open || document.querySelector('.figure-view[open], .note-dialog[open]')) return;
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) { e.stopImmediatePropagation(); e.preventDefault(); return; }  // 阅读器里不弹全站搜索
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    const flip = S.mode === 'flip';
    const k = e.key;
    if (k === 'Escape') { if (S.tocOpen) closeToc(); else if (!document.fullscreenElement) close(); }
    else if (k === 'ArrowRight' || (flip && (k === 'PageDown' || (k === ' ' && !e.shiftKey)))) { if (flip || k === 'ArrowRight') { e.preventDefault(); turn(1); } }
    else if (k === 'ArrowLeft' || (flip && (k === 'PageUp' || (k === ' ' && e.shiftKey)))) { if (flip || k === 'ArrowLeft') { e.preventDefault(); turn(-1); } }
    else if (flip && k === 'Home') { e.preventDefault(); goSpread(0); }
    else if (flip && k === 'End') { e.preventDefault(); goSpread(1e6); }
    else if (k === 'f' || k === 'F') toggleFull();
    else if (k === 't' || k === 'T') (S.tocOpen ? closeToc() : openToc());
    else if (k === '+' || k === '=') setScale(1);
    else if (k === '-') setScale(-1);
    else if (k === 'm' || k === 'M') setMode(S.mode === 'flip' ? 'scroll' : 'flip');
    else return;
  }, true);

  /* ── 打开 / 关闭 ── */
  async function open(path, { full = true, hash = '' } = {}) {
    if (S.open) return;
    if (!R) build();
    S.open = true;
    R.hidden = false; document.documentElement.classList.add('rd-on');
    if (full && R.requestFullscreen) R.requestFullscreen().catch(() => {});   // 必须在点击的同一时刻发起
    await manifest();
    let i = path ? M.index.get(path) : undefined;
    if (i == null) {
      i = M.index.get(unitPath());
      if (i == null) {
        try { const l = JSON.parse(getPref('xhd.last')); i = M.index.get(`/book/${l.slug}/`); } catch { /* ignore */ }
      }
    }
    if (i == null) i = Math.max(0, M.units.findIndex(u => u.w));
    S.origin = { path: location.pathname + location.search.replace(/([?&])read=1&?/, '$1').replace(/[?&]$/, '') + location.hash, title: document.title, unit: M.index.get(unitPath()) };
    S.startI = i;
    applyGeometry();
    await show(i, { hash: hash || location.hash });
    (S.mode === 'scroll' ? els.scroll : R).focus?.();
    if (S.mode === 'flip') requestAnimationFrame(() => relayout(true));
  }
  function close() {
    if (!S.open) return;
    S.open = false; closeToc(); mo?.disconnect();
    if (document.fullscreenElement) document.exitFullscreen?.();
    R.hidden = true; document.documentElement.classList.remove('rd-on');
    const o = S.origin, i = S.cur?.i;
    els.view.replaceChildren(); els.sheet.replaceChildren(); els.ghost.replaceChildren(); els.anim.replaceChildren();
    S.cur = null;
    if (o?.unit != null && i != null && i !== o.unit) { location.assign(BASE + M.units[i].u); return; }   // 读到了别的小节：真正跳过去
    try { history.replaceState(history.state, '', o.path); } catch { /* ignore */ }
    document.title = o.title;
    // 目录页的「继续阅读」同步一下
    document.dispatchEvent(new Event('bookmarkchange'));

  }

  document.addEventListener('click', e => {
    const b = e.target.closest('[data-rd-open]');
    if (!b) return;
    e.preventDefault();
    const p = b.dataset.rdOpen;
    open(p || null, { full: true });
  });
  document.addEventListener('keydown', e => {
    const b = e.target.closest?.('[data-rd-open]');
    if (b && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); open(b.dataset.rdOpen || null, { full: true }); }
  });
  if (/[?&]read=1\b/.test(location.search)) addEventListener('load', () => open(null, { full: false }));

  window.xhdReader = { open, close };
})();
