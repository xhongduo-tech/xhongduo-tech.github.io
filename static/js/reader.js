/* 全屏阅读器：把整本书当成一本真正的书来读。
 *   翻页模式：多栏排版成「页」，宽屏左右两页（摊开的书），窄屏单页；左右键 / 点击页边 / 滑动 = 翻页，带 3D 翻页动画
 *   滚动模式：上下滑动阅读，节末可切换上下节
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
  const {style, openOptions, setScale} = xhdReading;
  const TURN_MS = 680;
  const compact = matchMedia('(max-width:760px), (max-height:520px) and (max-width:960px)');
  // 横向拖动这些区域只浏览局部内容，避免在表格、公式或交互图内翻页。
  const localPan = 'pre,.codehilite,.media-frame,.media-strip,.table-wrap,table,.math-inline,.math-display,.katex,.fig,.study-plot,.w-mount';
  const KATEX = `${BASE}/static/vendor/katex/`;
  const MATH_OPTS = { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }], throwOnError: false, trust: true, strict: false };

  let M = null, MP = null;            // reader.json（M 是取回后的内容，MP 是取回中的 Promise）
  const manifest = () => (MP ||= fetch(`${BASE}/reader.json`).then(r => r.json()).then(j => { j.index = new Map(j.units.map((u, i) => [u.u, i])); return (M = j); }));
  const unitPath = () => { let p = location.pathname; if (BASE && p.startsWith(BASE)) p = p.slice(BASE.length); return p.endsWith('/') ? p : p + '/'; };

  /* ── 状态 ── */
  const S = {
    open: false, mode: getPref('xhd.reader.mode') === 'scroll' ? 'scroll' : 'flip',
    cur: null,            // { i, flow, cols, spread }
    g: null,              // 几何
    busy: false, origin: null, startI: -1, tocOpen: false,
  };
  let R = null, els = {};   // 阅读器 DOM

  // 下载清单只含已验证的 PDF。没有预生成文件时保留原来的浏览器排版入口。
  let editions;
  function upgradePdf(root = document) {
    const links = $$('[data-pdf-all],[data-pdf-volume]',root);
    if (!links.length) return;
    editions ||= fetch(BASE + '/editions.json').then(r => r.ok ? r.json() : {}).catch(() => ({}));
    editions.then(files => {
      for (const link of links) {
        const number = link.dataset.pdfVolume;
        const file = number ? 'llm-book-vol-'+number+'.pdf' : 'llm-book.pdf';
        if (!files[file]) continue;
        link.href = BASE + '/' + file;
        link.download = number ? 'LLM-全书-卷'+number+'.pdf' : 'LLM-全书.pdf';
        link.removeAttribute('target');
        const size = (files[file]/1e6).toFixed(1)+' MB';
        link.title = '直接下载'+(number ? '本卷' : '全书')+' PDF · '+size;
        if (number) link.append(' · '+size);
      }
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
  // 只保留最近五个单元（含前后预读）。长时间翻阅时不会把已读章节全部留在内存。
  const cache = new Map();
  async function fetchUnit(i) {
    if (cache.has(i)) {
      const hit = cache.get(i);
      cache.delete(i);
      cache.set(i, hit);
      return hit;
    }
    const u = M.units[i];
    const p = fetch(BASE + u.u).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }).then(html => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const art = doc.querySelector('article.page');
      if (!art) throw new Error('no article');
      $$('.crumbrow, .crumbs, .folio, .rd-tools', art).forEach(e => e.remove());
      return { html: art.outerHTML, math: !!doc.querySelector('link[href*="katex"]'), widgets: !!art.querySelector('.fig.widget') };
    });
    cache.set(i, p);
    if (cache.size > 5) cache.delete(cache.keys().next().value);
    p.catch(() => { if (cache.get(i) === p) cache.delete(i); });
    return p;
  }
  const prefetch = i => { if (M.units[i] && !cache.has(i)) fetchUnit(i).catch(() => {}); };

  /* 在幽灵容器里把单元渲染好：公式 → 组件 → 复制按钮 → 量出有几页 */
  async function prepare(i) {
    const d = await fetchUnit(i);
    const holder = document.createElement('div'); holder.innerHTML = d.html;
    const flow = holder.firstElementChild;
    flow.classList.add('rd-flow'); flow.dataset.unit = i;
    prepareExercises(flow);
    if (article && currentSlug === slugOf(i)) mirrorExercises(article, flow);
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
    const n = !compact.matches && W >= 900 && W / H > 1.1 ? 2 : 1;
    const full = compact.matches;  // 手机：纸张铺满
    const Hb = Math.floor(full ? H : Math.min(H - 28, 1000));
    const Wp = Math.floor(full ? W : Math.min(n === 2 ? (W - 144) / 2 : W - 112, Math.max(510, Hb * .86), 760));
    const px = clamp(Math.round(Wp * (full ? .051 : .078)), 16, 58);
    const pt = full ? (Hb < 480 ? 10 : 36) : Hb < 480 ? 12 : 43;
    const pb = full ? 10 : Hb < 480 ? 12 : 42;
    const cw = Wp - 2 * px, G = 2 * px, Hc = Hb - pt - pb;
    return { W, H, n, full, Wp, Wb: n * Wp, Hb, px, pt, cw, G, Hc, vw: n * cw + (n - 1) * G, step: cw + G };
  }
  function applyGeometry() {
    const g = S.g = geometry();
    const st = R.style;
    for (const [k, v] of Object.entries({ Wp: g.Wp, Wb: g.Wb, Hb: g.Hb, px: g.px, pt: g.pt, cw: g.cw, G: g.G, Hc: g.Hc, vw: g.vw })) st.setProperty('--' + k, v + 'px');
    R.dataset.n = g.n;
    R.classList.toggle('rd-short', g.Hb < 480);
    // 正文字号随「一页有多高」自动放大缩小：大屏不再显得稀疏，小屏不会挤；用户的 A−/A+ 在此基础上再缩放
    const base = g.full || S.mode === 'scroll' ? 16 : clamp(Math.round(g.Hb / 48 * 2) / 2, 15, 18);
    document.documentElement.style.setProperty('--rd-base', base);
    document.documentElement.style.setProperty('--rd-scale', style.scale);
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
    pin = null;
    S.cur = u;
    if (S.mode === 'scroll') { els.sheet.replaceChildren(u.flow); u.flow.style.transform = ''; }
    else { els.view.replaceChildren(u.flow); u.spread = clamp(spread, 0, spreadsOf(u) - 1); setX(u.flow, u.spread); }
  }
  const unit = () => M.units[S.cur.i];

  /* 标题 / 页码 / 进度 / 书签 */
  function paint() {
    const u = unit(), c = S.cur, g = S.g;
    if (els.title.textContent !== u.t) {
      els.title.textContent = u.t;
      document.title = `${u.t} · 阅读`;
    }
    let frac, label;
    if (S.mode === 'flip') {
      const a = c.spread * g.n + 1, b = Math.min(a + g.n - 1, c.cols);
      label = `第 ${a}${b > a ? '–' + b : ''} / ${c.cols} 页`;
      els.runL.textContent = '《LLM 全书》'; els.runR.textContent = u.t;
      els.folL.textContent = a; els.folR.textContent = g.n === 2 && a + 1 <= c.cols ? a + 1 : '';
      frac = b / c.cols;
    } else {
      const sc = els.scroll, distance = sc.scrollHeight - sc.clientHeight;
      frac = distance > 0 ? clamp(sc.scrollTop / distance, 0, 1) : 0;
      label = `${Math.round(frac * 100)}%`;
    }
    if (els.pos.textContent !== label) els.pos.textContent = label;
    if (S.mode === 'flip') {
      els.seek.max = spreadsOf(c);
      els.seek.value = c.spread + 1;
      els.seek.disabled = spreadsOf(c) < 2;
      els.seek.style.setProperty('--progress', (100 * c.spread / Math.max(1,spreadsOf(c)-1)).toFixed(2) + '%');
      els.seek.setAttribute('aria-valuetext',label);
    }
    els.prog.style.width = (clamp(frac,0,1)*100).toFixed(2) + '%';
    scheduleSave();
    if (S.mode === 'scroll' && els.title.dataset.unit === String(c.i) && els.title.dataset.mode === S.mode) return;
    const first = c.i === 0 && (S.mode === 'scroll' || c.spread === 0);
    const last = c.i === M.units.length - 1 && (S.mode === 'scroll' || c.spread >= spreadsOf(c) - 1);
    for (const btn of $$('button[data-a=prev]', R)) btn.disabled = first;
    for (const btn of $$('button[data-a=next]', R)) btn.disabled = last;
    if (els.title.dataset.unit === String(c.i) && els.title.dataset.mode === S.mode) return;
    els.title.dataset.mode = S.mode;
    els.title.dataset.unit = c.i;
    const before = M.units[c.i - 1], after = M.units[c.i + 1];
    $('.rd-endnav [data-a=prev]', R).textContent = before?.k === 'c' ? '← 章首' : '← 上一节';
    $('.rd-endnav [data-a=next]', R).textContent = after?.k === 'c' ? '下一章 →' : u.k === 'c' ? '开始本章 →' : '下一节 →';
    if (S.mode === 'scroll') {
      const prev = $('.rd-foot [data-a=prev]', R), next = $('.rd-foot [data-a=next]', R);
      prev.textContent = before?.k === 'c' ? '章首' : '上一节';
      next.textContent = after?.k === 'c' ? '下一章' : u.k === 'c' ? '开始本章' : '下一节';
      prev.setAttribute('aria-label',prev.textContent);
      next.setAttribute('aria-label',next.textContent);
    }
    // PDF 链接：本节 / 本章
    const ch = u.c, sl = u.u.replace(/^\/book\/|\/$/g, '');
    els.pdfSec.href = `${BASE}/book/pdf/?${u.k === 's' ? 's=' + sl : 'c=' + ch}`;
    els.pdfSec.textContent = u.k === 's' ? '本节 PDF' : '本章 PDF';
    els.pdfCh.hidden = u.k !== 's';
    els.pdfCh.href = `${BASE}/book/pdf/?c=${ch}`;
  }
  function remember() {
    const u = unit(), slug = u.u.replace(/^\/book\/|\/$/g, '');
    setPref('xhd.last', JSON.stringify({ slug, t: u.t, at: Date.now() }));
    setPref('xhd.book.vol-' + u.v, slug);
    try { history.replaceState(history.state, '', BASE + u.u + '?read=1'); } catch { /* file:// 等 */ }   // 刷新页面会回到阅读器
  }

  async function show(i, { spread = 0, last = false, hash = '' } = {}) {
    S.busy = true; R.classList.add('loading');
    try {
      const u = await prepare(i);
      if (!S.open) return;
      mount(u, last ? spreadsOf(u) - 1 : spread);
      if (S.mode === 'scroll') els.scroll.scrollTop = 0;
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
        const u = await prepare(j);
        R.classList.remove('loading');
        dst = { u, spread: dir > 0 ? 0 : spreadsOf(u) - 1 };
      }
      c.flow.__cols = c.cols; dst.u.flow.__cols = dst.u.cols;
      const n = g.n, sA = c.spread, sB = dst.spread;
      // 手机不复制整节的公式、插图和交互组件来制作翻页动画。
      if (!reduced && !g.full) await animate(dir, n, c, sA, dst.u, sB);
      if (!S.open || S.cur !== c) return;
      // 提交
      if (dst.u !== c) { mount(dst.u, sB); watch(dst.u); remember(); prefetch(dst.u.i + dir); }
      else { c.spread = sB; setX(c.flow, sB); }
      els.anim.replaceChildren();
      if (!reduced && g.full) els.view.animate(
        [{ transform: 'translateX(' + dir * 16 + 'px)', opacity: .75 }, { transform: 'none', opacity: 1 }],
        {duration: 145, easing:'ease-out'});
      paint();
    } catch (e) { console.error(e); els.anim.replaceChildren(); }
    S.busy = false; R.classList.remove('loading');
  }

  function bump(dir) {   // 到头了：书页轻轻弹一下
    if (reduced) return;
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
    revealExercise(el);
    for (let parent = el.parentElement; parent && parent !== S.cur.flow; parent = parent.parentElement) {
      if (parent.matches('details:not([open])')) {
        parent.open = true;
        parent.addEventListener('toggle', () => relayout(false, el), { once: true });
      }
    }
    if (S.mode === 'flip') {
      S.cur.cols = countCols(S.cur.flow);
      goSpread(Math.floor(colOf(S.cur.flow, el) / S.g.n));
      S.cur.mark = el;
    }
    else el.scrollIntoView({ block: 'start' });
  }
  function goSpread(s) {
    const c = S.cur; c.spread = clamp(s, 0, spreadsOf(c) - 1); setX(c.flow, c.spread); paint();
  }

  /* 内容变了（展开「深入」、组件重绘、字号 / 窗口变化）：重新数页，保住当前阅读位置 */
  let mo = null, moTimer = 0;
  function watch(u) {
    mo?.disconnect();
    mo = new MutationObserver(records => {
      invalidateBlocks(u.flow, records);
      cancelAnimationFrame(moTimer);
      moTimer = requestAnimationFrame(() => relayout(false));
    });
    mo.observe(u.flow, { childList: true, subtree: true, characterData: true });
    // 插入带 open 的正文也会异步触发 toggle。只有读者改变展开状态才重新定位。
    const states = new Map($$('details', u.flow).map(d => [d, d.open]));
    u.flow.addEventListener('toggle', ({ target }) => {
      if (states.get(target) === target.open) return;
      states.set(target, target.open);
      relayout(false, $('summary', target) || target);
    }, true);
  }
  function anchor() {
    const c = S.cur; if (!c || S.mode !== 'flip') return null;
    // 跳转或重排后优先保留读者选定的段落，避免反复切换时逐页往前偏移。
    if (c.mark && c.flow.contains(c.mark) && Math.floor(colOf(c.flow,c.mark) / S.g.n) === c.spread) return c.mark;
    c.mark = null;
    const lo = c.spread * S.g.step * S.g.n - 2, fr = c.flow.getBoundingClientRect();
    return firstBlock(c.flow, r => r.left - fr.left >= lo || r.right - fr.left > lo + 12);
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
    if (a) c.mark = a;
    const s = a && c.flow.contains(a) ? Math.floor(colOf(c.flow, a) / S.g.n) : c.spread;
    c.spread = clamp(s, 0, spreadsOf(c) - 1); setX(c.flow, c.spread);
    paint();
  }

  /* ── 模式 / 字号 / 主题 ── */
  function syncMode() {
    const flip = S.mode === 'flip';
    els.seek.hidden = !flip;
    for (const [dir, word] of [['prev','上'], ['next','下']]) {
      const b = $('.rd-foot [data-a=' + dir + ']',R);
      const label = word + (flip ? '一页' : '一节');
      b.setAttribute('aria-label', label);
      b.textContent = flip ? (dir === 'prev' ? '←' : '→') : label;
    }
    for (const b of $$('.rd-seg button', R)) {
      b.classList.toggle('on', b.dataset.mode === S.mode);
      b.setAttribute('aria-pressed', b.dataset.mode === S.mode);
    }
  }
  async function setMode(m) {
    if (m === S.mode || !S.cur || S.busy) return;
    const a = visibleBlock();
    pin = null;
    S.mode = m; setPref('xhd.reader.mode', m); R.dataset.mode = m;
    syncMode();
    const c = S.cur;
    applyGeometry();
    if (m === 'scroll') {
      els.sheet.replaceChildren(c.flow); c.flow.style.transform = '';
      if (a && a !== $('h1', c.flow)) a.scrollIntoView({block:'start', behavior:'instant'});
      else els.scroll.scrollTop = 0;
    } else {
      els.view.replaceChildren(c.flow);
      c.cols = countCols(c.flow);
      c.mark = a;
      c.spread = a ? Math.floor(colOf(c.flow, a) / S.g.n) : 0;
      c.spread = clamp(c.spread, 0, spreadsOf(c) - 1); setX(c.flow, c.spread);
    }
    paint();
  }
  /* 普通页和阅读器共用排版。按正文块定位，避免变更字号或切换模式后跳回开头。 */
  const root = document.documentElement;
  const article = $('.chapter > article.page');
  const currentSlug = $('.layout[data-chapter]')?.dataset.chapter;
  // 普通页的 PDF 菜单和章节要点在翻页版会隐藏，不能计入跨模式书签。
  const blockSelector = 'h1,h2,h3,p,li,figure,pre,table,summary';
  const blockCache = new WeakMap();
  function invalidateBlocks(flow, records) {
    if (!blockCache.has(flow)) return;
    for (const change of records) {
      for (const node of [...change.addedNodes, ...change.removedNodes]) {
        if (node.nodeType === 1 && (node.matches(blockSelector) || node.querySelector(blockSelector))) {
          blockCache.delete(flow);
          return;
        }
      }
    }
  }
  function blocks(flow) {
    if (!blockCache.has(flow)) {
      const list = $$(blockSelector, flow).filter(el => !el.closest('.crumbrow,.sec-points,.volume-opening'));
      blockCache.set(flow, list);
    }
    return blockCache.get(flow);
  }
  // 书签编号包含折叠题组。按块尾位置二分，遇到隐藏内容向前找到有尺寸的块，
  // 不必为每次停顿逐个测量从节首到当前位置的数百个元素。
  function firstBlock(flow, reached) {
    const list = blocks(flow);
    let lo = 0, hi = list.length - 1, match = null;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      let i = mid, rect = list[i].getBoundingClientRect();
      while (i > lo && !rect.width) rect = list[--i].getBoundingClientRect();
      if (rect.width && reached(rect)) {
        match = list[i];
        hi = i - 1;
      } else lo = mid + 1;
    }
    return match;
  }
  const slugOf = i => M.units[i].u.slice(6,-1);
  const positionKey = slug => 'xhd.reader.position.' + slug;
  // 图与图注始终留在正文。只在浏览器增强题组，打印和无脚本页面保留全部问答。
  function showExercises(group, open) {
    const button = $('.exercise-toggle', group);
    if (!button) return;
    $('.study-questions', group).hidden = !open;
    button.setAttribute('aria-expanded', open);
  }
  function revealExercise(el) {
    const group = el.closest('.point-study');
    if (group) showExercises(group, true);
  }
  function mirrorExercises(source, dest) {
    // 两份正文来自同一小节，按稳定的知识点编号同步已展开的题组与答案。
    for (const group of $$('.point-study', source)) {
      const other = $('#' + group.id, dest);
      if (!other) continue;
      showExercises(other, !$('.study-questions', group).hidden);
      const tasks = $$('.study-task', other);
      $$('.study-task', group).forEach((task, i) => { tasks[i].open = task.open; });
    }
  }
  function prepareExercises(flow) {
    for (const group of $$('.point-study', flow)) {
      const caption = $('figcaption',group);
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'exercise-toggle';
      button.textContent = '练习 · ' + $$('.study-task',group).length;
      button.setAttribute('aria-label', group.getAttribute('aria-label'));
      caption.append(button);
      showExercises(group, style.exercises === 'inline');
      button.onclick = () => {
        showExercises(group, button.getAttribute('aria-expanded') !== 'true');
        if (S.cur) relayout(false, $('figure', group));
      };
    }
  }
  function visibleBlock() {
    if (S.cur && S.mode === 'flip') return anchor();
    const flow = S.cur?.flow || article;
    if (!flow) return;
    const top = scrollOrigin();
    // 图注的最后几个像素可能仍露在工具栏下，优先记住正在读的题目。
    for (const task of $$('.study-task[open]',flow)) {
      const rect = task.getBoundingClientRect();
      if (rect.bottom > top + 6 && rect.top < top + 80) return $('summary',task);
    }
    return firstBlock(flow, rect => rect.bottom > Math.max(0, top) + 12);
  }
  function currentPosition(el = visibleBlock()) {
    const flow = S.cur?.flow || article;
    if (!flow) return 0;
    const list = blocks(flow);
    const index = list.indexOf(el);
    if (!el) return list.length - 1;
    if (index >= 0) return index;
    const anchor = el.closest('figure,li,p,h2') || $('h2,p,figure,summary',el);
    return Math.max(0, list.indexOf(anchor));
  }
  // Safari 旋转屏幕后常会保留旧的像素位置。按正文块和块内进度重排，
  // 而不是按整页高度折算，避免长代码、表格前后的阅读位置大幅漂移。
  let pin, pinTimer;
  function scrollOrigin() {
    return S.cur ? els.scroll.getBoundingClientRect().top : $('.crumbrow',article).getBoundingClientRect().bottom;
  }
  function pinScroll(el) {
    if (!el || (S.cur && S.mode === 'flip') || pinTimer) return;
    const rect = el.getBoundingClientRect();
    const offset = rect.top - scrollOrigin();
    pin = {el, offset, h:rect.height, w:innerWidth, atStart:(S.cur ? els.scroll.scrollTop : scrollY) < 1};
  }
  addEventListener('resize', () => {
    if (!pin || (pin.w === innerWidth && !pinTimer)) return;
    clearTimeout(pinTimer);
    pinTimer = setTimeout(() => {
      pinTimer = 0;
      if (!pin || (S.open && (!S.cur || S.mode !== 'scroll')) || !(S.cur?.flow || article)?.contains(pin.el)) return;
      const {el, offset, h, atStart} = pin;
      const rect = el.getBoundingClientRect();
      if (rect.height && !atStart) {
        const y = offset < 0 && h ? offset * rect.height / h : offset;
        (S.cur ? els.scroll : window).scrollBy({top:rect.top - scrollOrigin() - y, behavior:'instant'});
      }
      pinScroll(el);
    }, 150);
  });
  function savePosition() {
    const flow = S.cur?.flow || article;
    if (!flow || (S.open && !S.cur)) return;
    const key = positionKey(S.cur ? slugOf(S.cur.i) : currentSlug);
    const el = visibleBlock();
    pinScroll(el);
    const index = currentPosition(el);
    setPref(key, index);
    // 答案已打开时，跨模式重排后仍停在这道题上。
    setPref(key + '.answer', blocks(flow)[index]?.closest('details[open]') ? index : '');
    return index;
  }
  let saveTimer;
  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(savePosition, 160);
  }
  function flushPosition() {
    clearTimeout(saveTimer);
    if (!pinTimer) return savePosition();
  }
  addEventListener('pagehide', flushPosition);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flushPosition();
    else if (S.open) requestAnimationFrame(() => relayout(true));
  });
  addEventListener('pageshow', e => {
    if (e.persisted && S.open) requestAnimationFrame(() => relayout(true));
  });
  function restoreBlock(flow, index) {
    const el = blocks(flow)[index];
    if (!el || index <= 0) return;
    if (el.closest('.study-questions')) revealExercise(el);
    const slug = S.cur ? slugOf(S.cur.i) : currentSlug;
    const answerOpen = +getPref(positionKey(slug) + '.answer') === index;
    for (let p = el.parentElement; p && p !== flow; p = p.parentElement) {
      if (!p.matches('details')) continue;
      if (p === el.parentElement && el.matches('summary') && !answerOpen) continue;
      p.open = true;
    }
    if (S.cur && S.mode === 'flip') relayout(false,el);
    else el.scrollIntoView({block:'start',behavior:'instant'});
  }
  function applyStyle() {
    if (root.dataset.exercises !== style.exercises) {
      root.dataset.exercises = style.exercises;
      for (const group of $$('.page .point-study')) showExercises(group, style.exercises === 'inline');
    }
    xhdReading.apply();
  }
  function updateStyle() {
    let el = visibleBlock();
    if (root.dataset.exercises !== style.exercises && el?.closest('.study-questions'))
      el = $('figure', el.closest('.point-study'));
    const top = el?.getBoundingClientRect().top;
    applyStyle();
    if (S.cur) relayout(true, el);
    if (el && !(S.cur && S.mode === 'flip')) {
      (S.cur ? els.scroll : window).scrollBy({top:el.getBoundingClientRect().top - top,behavior:'instant'});
    }
  }
  xhdReading.onChange = updateStyle;
  applyStyle();

  if (article) {
    prepareExercises(article);
    new MutationObserver(records => invalidateBlocks(article,records)).observe(article,{childList:true, subtree:true});
    function revealLinkedStudy() {
      if (!S.open && location.hash.startsWith('#study-')) {
        const target = document.getElementById(location.hash.slice(1));
        if (target) revealExercise(target);
      }
    }
    revealLinkedStudy();
    addEventListener('hashchange', revealLinkedStudy);
    const side = $('.sidebar'), rail = $('.rail'), drawer = $('#reading-nav');
    const menu = $('#reading-menu'), layout = side.parentElement;
    const center = () => {
      const box = $('.sidebar-in',side), link = $('[aria-current]',box);
      if (link && box.clientHeight) box.scrollTop += link.getBoundingClientRect().top - box.getBoundingClientRect().top - box.clientHeight * .28;
    };
    center();
    menu.hidden = false;
    menu.onclick = () => {
      drawer.append(rail,side);
      drawer.showModal();
      drawer.scrollTop = 0;
    };
    drawer.onclose = () => { layout.prepend(side); layout.append(rail); center(); };
    $('.rd-tools [data-a=options]').onclick = openOptions;
    const meter = $('.reading-meter'), percent = $('.read-percent');
    function progress() {
      if (S.open) return;
      const end = article.getBoundingClientRect().bottom + scrollY - innerHeight;
      const value = Math.round(100 * clamp(scrollY / Math.max(1,end), 0, 1));
      meter.style.transform = 'scaleX(' + value/100 + ')';
      percent.textContent = value + '%';
    }
    progress();
    addEventListener('scroll', () => { if (!S.open) { progress(); scheduleSave(); } }, {passive:true});
    addEventListener('resize', progress);
    if (window.ResizeObserver) new ResizeObserver(progress).observe(article);
    if (new URLSearchParams(location.search).has('resume') && !location.hash) {
      const index = +getPref(positionKey(currentSlug));
      addEventListener('load', async () => {
        await document.fonts.ready;
        if (!S.open && !scrollY) restoreBlock(article,index);
      });
    }
  }
  document.addEventListener('click', e => {
    for (const d of $$('.pdfm[open],.rd-pdf[open]')) if (!d.contains(e.target) || e.target.closest('a')) d.open = false;
  });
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
    const selected = active || $('.rd-tc.open', els.toc);
    selected?.classList.add('cur');
    selected?.setAttribute('aria-current', 'page');
    if (!active) return;
    const entries = document.createDocumentFragment();
    for (const title of $$('.notes h2[id], .notes details.supplement > summary, .chapter-lab[id]', S.cur.flow)) {
      const link = document.createElement('a');
      link.className = 'rd-ts rd-subhead';
      link.href = active.href + '#' + encodeURIComponent(title.id);
      link.textContent = title.matches('.chapter-lab') ? '章末实验' : title.textContent.replace(/#$/, '').trim();
      entries.append(link);
    }
    active.after(entries);
  }
  function openToc() {
    if (!S.cur) return;
    buildToc(); S.tocOpen = true; $('[data-a=toc]',R).setAttribute('aria-expanded','true'); els.toc.classList.add('open');
    const selected = $('.cur',els.toc);
    selected?.focus({preventScroll:true});
    selected?.scrollIntoView({ block:'center', behavior:'instant' });
  }
  function closeToc() {
    const b = $('[data-a=toc]',R);
    if (els.toc.contains(document.activeElement)) b.focus({preventScroll:true});
    b.setAttribute('aria-expanded','false');
    S.tocOpen = false;
    els.toc.classList.remove('open');
  }

  // 移动 WebKit 的多栏排版中，原生滚动层偶尔变为空白。只替代这些容器的拖动，
  // 代码、表格可以沿横轴滑动，超高的外层图文容器仍可沿纵轴阅读。
  function bindColumnPan() {
    if (!CSS.supports('font: -apple-system-body') || !matchMedia('(pointer:coarse)').matches) return;
    const boxes = 'pre,.codehilite,.media-strip,.table-wrap,.math-inline,.math-display,.study-figure,.study-task,.admonition,.callout,.fig';
    function scrollers(target) {
      let x, y;
      for (let box = target.closest(boxes); box && box !== S.cur?.flow; box = box.parentElement) {
        if (!box.matches(boxes)) continue;
        if (box.scrollWidth > box.clientWidth + 1) x ||= box;
        if (box.scrollHeight > box.clientHeight + 1) y ||= box;
      }
      return {x, y};
    }
    els.book.addEventListener('keydown', e => {
      if (!e.key.startsWith('Arrow') || !e.target.matches(boxes) || e.defaultPrevented) return;
      const {x, y} = scrollers(e.target);
      if (x && ['ArrowLeft','ArrowRight'].includes(e.key)) x.scrollLeft += e.key === 'ArrowLeft' ? -44 : 44;
      else if (y && ['ArrowUp','ArrowDown'].includes(e.key)) y.scrollTop += e.key === 'ArrowUp' ? -44 : 44;
      else return;
      e.preventDefault();
    });
    let drag;
    els.book.addEventListener('pointerdown', e => {
      drag = null;
      if (!e.isPrimary || e.pointerType === 'mouse' || e.clientX < 24 || innerWidth - e.clientX < 24 || window.visualViewport?.scale > 1.01 || e.target.closest('button,a,input,select,textarea,.w-mount')) return;
      const {x, y} = scrollers(e.target);
      if (x || y) drag = {id:e.pointerId, sx:e.clientX, sy:e.clientY, x, y, left:x?.scrollLeft, top:y?.scrollTop};
    });
    els.book.addEventListener('pointermove', e => {
      if (drag?.id !== e.pointerId || !window.getSelection()?.isCollapsed) return;
      const dx = drag.sx - e.clientX, dy = drag.sy - e.clientY;
      if (Math.abs(dx) + Math.abs(dy) < 5) return;
      if (drag.x) drag.x.scrollLeft = drag.left + dx;
      if (drag.y) drag.y.scrollTop = drag.top + dy;
      drag.moved = true;
    });
    els.book.addEventListener('pointercancel', () => { drag = null; });
    return e => {
      const moved = !!drag && drag.id === e?.pointerId && drag.moved;
      drag = null;
      return moved;
    };
  }

  /* ── DOM ── */
  function build() {
    R = document.createElement('div');
    R.id = 'reader'; R.className = 'rd'; R.hidden = true; R.tabIndex = -1; R.dataset.mode = S.mode;
    R.setAttribute('role', 'dialog'); R.setAttribute('aria-modal', 'true'); R.setAttribute('aria-label', '阅读器');
    R.innerHTML = `
      ${$('#rd-toolbar').innerHTML}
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
        <aside id="rd-toc" class="rd-toc" aria-label="阅读目录"></aside>
      </div>
      <footer class="rd-foot"><div class="rd-prog"><i></i></div><button type="button" data-a="prev" aria-label="向前">←</button><input class="rd-seek" type="range" aria-label="本节翻页进度" min="1" max="1" value="1"><span class="rd-pos"></span><button type="button" data-a="next" aria-label="向后">→</button><span class="rd-keys hide-sm">← → 翻页 · Esc 退出 · F 全屏</span></footer>`;
    document.body.append(R);
    const q = s => $(s, R);
    els = {
      main: q('.rd-main'), book: q('.rd-book'), view: q('.rd-view:not(.ghost)'), ghost: q('.rd-view.ghost'), anim: q('.rd-anim'),
      scroll: q('.rd-scroll'), sheet: q('.rd-sheet'), toc: q('.rd-toc'), title: q('.rd-title'), pos: q('.rd-pos'), seek: q('.rd-seek'), prog: q('.rd-prog i'),
      runL: q('.rd-runs .l'), runR: q('.rd-runs .r'), folL: q('.rd-folios .l'), folR: q('.rd-folios .r'),
      pdfSec: q('[data-pdf=sec]'), pdfCh: q('[data-pdf=ch]'),
    };
    if (!R.requestFullscreen) q('[data-a=full]').hidden = true;
    q('[data-a=toc]').setAttribute('aria-controls', 'rd-toc');
    els.seek.addEventListener('input', () => {
      if (!S.cur || S.busy) return;
      closeToc();
      goSpread(+els.seek.value - 1);
    });
    upgradePdf(R);
    syncMode();

    R.addEventListener('click', e => {
      if (e.target.closest('.reading-dialog')) return;
      const t = e.target.closest('[data-a], button[data-mode], .rd-toc a');
      if (S.tocOpen && !e.target.closest('.rd-toc,[data-a=toc]')) { closeToc(); if (t?.matches('.rd-hit')) return; }
      if (!t || ((!S.cur || S.busy) && !t.matches('[data-a=close]'))) return;
      if (t.matches('.rd-toc a')) {
        e.preventDefault();
        if (t.hash) { closeToc(); jump(t.hash); }
        else jumpTo(+t.dataset.i);
        return;
      }
      if (t.dataset.mode) return setMode(t.dataset.mode);
      ({
        close, toc: () => (S.tocOpen ? closeToc() : openToc()), prev: () => turn(-1), next: () => turn(1),
        options: openOptions, full: toggleFull,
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
    let paintFrame = 0;
    els.scroll.addEventListener('scroll', () => {
      if (!paintFrame) paintFrame = requestAnimationFrame(() => {
        paintFrame = 0;
        if (S.cur && S.mode === 'scroll') paint();
      });
    }, { passive:true });
    // 触摸 / 鼠标拖拽翻页
    const endPan = bindColumnPan();
    let sx = 0, sy = 0, sid = null, st = 0, lastSwipe = -Infinity;
    els.book.addEventListener('click',e => {
      if (e.detail && performance.now() - lastSwipe < 320) { e.preventDefault(); e.stopPropagation(); }
    },true);
    const cancelGesture = () => { sid = null; endPan?.(); };
    // 第二根手指可能落在工具栏或阅读区外。整次捏合均交给系统，不补发翻页。
    document.addEventListener('pointerdown', e => {
      if (!e.isPrimary && S.open) { cancelGesture(); lastSwipe = performance.now(); }
    }, true);
    els.book.addEventListener('pointerdown', e => {
      if (!S.cur || S.tocOpen || !e.isPrimary || e.pointerType === 'mouse' || window.visualViewport?.scale > 1.01 ||
          e.clientX < 24 || innerWidth - e.clientX < 24 || !document.getSelection()?.isCollapsed ||
          e.target.closest(localPan + ',input,select,button,a,summary,textarea,[contenteditable]')) { sid = null; return; }
      sid = e.pointerId; sx = e.clientX; sy = e.clientY; st = Date.now();
    });
    els.book.addEventListener('pointerup', e => {
      if (endPan?.(e)) { sid = null; lastSwipe = performance.now(); return; }
      if (sid !== e.pointerId) return; sid = null;
      const dx = e.clientX - sx, dy = e.clientY - sy;
      if (!document.getSelection()?.isCollapsed || window.visualViewport?.scale > 1.01 || Date.now() - st > 650) return;
      if (Math.abs(dx) > clamp(S.g.Wp * .11, 34, 60) && Math.abs(dx) > Math.abs(dy) * 1.4) {
        // 部分浏览器会在滑动后向页边补发 click。
        lastSwipe = performance.now();
        turn(dx < 0 ? 1 : -1);
      }
    });
    els.book.addEventListener('pointercancel', cancelGesture);
    document.addEventListener('visibilitychange', cancelGesture);
    // 窗口大小
    // Safari 的工具栏、安全区与方向可能分多次改变，仅在实际排版尺寸稳定后重排。
    let rt = 0;
    function resizeReader() {
      if (!S.open) return;
      clearTimeout(rt);
      rt = setTimeout(() => {
        if (!S.open || !S.g) return;
        if (S.busy) return resizeReader();
        if (S.g.W !== els.main.clientWidth || S.g.H !== els.main.clientHeight || S.g.full !== compact.matches)
          relayout(true);
      }, 90);
    }
    addEventListener('resize', resizeReader);
    if (window.ResizeObserver) new ResizeObserver(resizeReader).observe(els.main);
    document.addEventListener('fullscreenchange', () => { R.classList.toggle('is-full', document.fullscreenElement === R); resizeReader(); });
    document.fonts?.addEventListener?.('loadingdone', () => { if (S.open) relayout(false); });
  }

  /* ── 键盘 ── */
  addEventListener('keydown', e => {
    if (!S.open || $('dialog[open]')) return;
    if (!S.cur) { if (e.key === 'Escape') close(); return; }
    if (e.key === ' ' && e.target.closest('button,summary')) return;
    if (e.key.startsWith('Arrow') && e.target.closest(localPan)) return;
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) { e.stopImmediatePropagation(); e.preventDefault(); return; }  // 阅读器里不弹全站搜索
    if ((typing && e.key !== 'Escape') || e.metaKey || e.ctrlKey || e.altKey) return;
    const flip = S.mode === 'flip';
    const k = e.key;
    if (k === 'Escape') { if (S.tocOpen) closeToc(); else if (!document.fullscreenElement) close(); }
    else if (S.tocOpen && k.toLowerCase() !== 't') return;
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
    const position = path && path === unitPath() ? savePosition() : null;
    if (!R) build();
    S.returnFocus = document.activeElement;
    S.origin = null;
    S.open = true;
    R.hidden = false; document.documentElement.classList.add('rd-on');
    if (full && R.requestFullscreen) R.requestFullscreen().catch(() => {});   // 必须在点击的同一时刻发起
    try { await manifest(); } catch {
      MP = null;
      close();
      window.alert('无法加载全书目录，请检查网络后重试。');
      return;
    }
    if (!S.open) return;
    let i = path ? M.index.get(path) : undefined;
    if (i == null) {
      i = M.index.get(unitPath());
      if (i == null) {
        try { const l = JSON.parse(getPref('xhd.last')); i = M.index.get(`/book/${l.slug}/`); } catch { /* ignore */ }
      }
    }
    if (i == null) i = 0;
    S.origin = { path: location.pathname + location.search.replace(/([?&])read=1&?/, '$1').replace(/[?&]$/, '') + location.hash, title: document.title, unit: M.index.get(unitPath()) };
    S.startI = i;
    applyGeometry();
    const target = hash || (position == null && i === S.origin.unit ? location.hash : '');
    const index = position ?? +getPref(positionKey(slugOf(i)));
    await show(i, { hash: target });
    if (S.cur && !target) restoreBlock(S.cur.flow, index);
    (S.mode === 'scroll' ? els.scroll : R).focus?.();
    if (S.mode === 'flip') requestAnimationFrame(() => relayout(true));
  }
  function close() {
    if (!S.open) return;
    const index = savePosition();
    clearTimeout(saveTimer);
    cache.clear();
    pin = null;
    S.open = false; S.busy = false; R.classList.remove('loading'); closeToc(); mo?.disconnect(); cancelAnimationFrame(moTimer); mo = null;
    if (document.fullscreenElement) document.exitFullscreen?.();
    R.hidden = true; document.documentElement.classList.remove('rd-on');
    S.returnFocus?.focus?.({preventScroll:true});
    const o = S.origin, i = S.cur?.i;
    if (article && S.cur && i === o?.unit) mirrorExercises(S.cur.flow, article);
    els.view.replaceChildren(); els.sheet.replaceChildren(); els.ghost.replaceChildren(); els.anim.replaceChildren();
    S.cur = null;
    if (!o) return;
    if (o?.unit != null && i != null && i !== o.unit) { location.assign(BASE + M.units[i].u + '?resume=1'); return; }   // 读到了别的小节：真正跳过去
    try { history.replaceState(history.state, '', o.path); } catch { /* ignore */ }
    document.title = o.title;
    if (article && i === o.unit) {
      if (index) restoreBlock(article, index);
      else window.scrollTo({top:0, behavior:'instant'});
    }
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
