/* 专题研究（做项目模块）前端：SVG 动画、交互组件、已读标记。
 *   {{fig:名字|图注}}       → 内联 SVG；带 data-anim 时进入视口依次出现，可重播
 *   {{rwidget:名字|图注}}   → W[名字]（本文件下方注册）
 * 零依赖；颜色全部走 CSS 变量，明暗主题自动适配。 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = 'http://www.w3.org/2000/svg';
  const mk = (ns) => (tag, attrs = {}, ...kids) => {
    const e = ns ? document.createElementNS(NS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'html') e.innerHTML = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    kids.flat().forEach(c => c != null && e.append(c.nodeType ? c : document.createTextNode(c)));
    return e;
  };
  const h = mk(false), s = mk(true);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (n, d = 1) => { const t = (+n).toFixed(d); return /^-0(\.0+)?$/.test(t) ? t.slice(1) : t; };
  const human = (b) => {
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let i = 0, v = Math.abs(b);
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (i === 0 || v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + ' ' + u[i];
  };
  function slider(min, max, step, value, on, format = String) {
    const input = h('input', {type: 'range', min, max, step, value});
    const output = h('output');
    function sync() {
      output.value = format(Number(input.value));
      input.setAttribute('aria-valuetext', output.value);
    }
    // Keep the native thumb / spoken value live, redraw expensive SVGs once per frame.
    let frame, rendered = input.value;
    function draw() {
      frame = 0;
      if (input.value === rendered) return;
      rendered = input.value;
      on(Number(rendered));
    }
    input.addEventListener('input', () => {
      sync();
      if (!frame) frame = requestAnimationFrame(draw);
    });
    input.addEventListener('change', () => {
      cancelAnimationFrame(frame);
      sync();
      draw();
    });
    sync();
    return [input, output];
  }
  const select = (opts, val, on) => { const e = h('select'); opts.forEach(([v, t]) => e.append(h('option', { value: v }, t))); e.value = val; e.addEventListener('change', () => on(e.value)); return e; };
  const row = (lab, ...ctrl) => h('label', { class: 'w-row' }, h('span', { class: 'w-lab' }, lab), ...ctrl.flat());
  const kv = (k, v) => h('div', { class: 'w-kv' }, h('span', {}, k), h('b', {}, v));
  const bar = (frac, hot) => h('div', { class: 'bar' + (hot ? ' hot' : '') }, h('i', { style: 'width:' + (clamp(frac, 0, 1) * 100) + '%' }));

  const W = {};

  /* ───────── KV cache 显存账本 ───────── */
  W.kvcache = (m) => {
    const st = { kind: 'gqa', L: 32, H: 8, d: 128, S: 4096, B: 8, bytes: 2, P: 8, cap: 80, c: 512, rope: 64 };
    const side = h('div', { class: 'w-side wide' });
    const heads = row('KV 头数', slider(1, 64, 1, st.H, v => { st.H = v; render(); }));
    const dimension = row('头维 d', slider(64, 256, 64, st.d, v => { st.d = v; render(); }));
    const compressed = row('压缩维 c', slider(128, 1024, 64, st.c, v => { st.c = v; render(); }));
    const body = h('div', { class: 'w-body' },
      h('div', { class: 'w-side' },
        row('注意力', select([['gqa', 'GQA（分组查询）'], ['mha', 'MHA（多头）'], ['mla', 'MLA（压缩潜变量）']], st.kind, v => { st.kind = v; render(); })),
        row('层数 L', slider(1, 120, 1, st.L, v => { st.L = v; render(); })),
        heads, dimension, compressed,
        row('序列长度', slider(7, 17, 1, 12, v => { st.S = Math.pow(2, v); render(); }, v => String(2 ** v))),
        row('并发请求', slider(1, 512, 1, st.B, v => { st.B = v; render(); })),
        row('缓存精度', select([['2', 'fp16 / bf16（2 字节）'], ['1', 'fp8 / int8（1 字节）'], ['0.5', 'int4（0.5 字节）']], '2', v => { st.bytes = +v; render(); })),
        row('参数量 (B)', slider(1, 70, 1, st.P, v => { st.P = v; render(); })),
        row('显存上限 GiB', slider(8, 192, 8, st.cap, v => { st.cap = v; render(); }))),
      side);
    const render = () => {
      heads.hidden = dimension.hidden = st.kind === 'mla';
      compressed.hidden = st.kind !== 'mla';
      const perTok = st.kind === 'mla' ? st.L * (st.c + st.rope) * st.bytes : 2 * st.L * st.H * st.d * st.bytes;
      const perReq = perTok * st.S, total = perReq * st.B, weights = st.P * 1e9 * 2;
      const capB = st.cap * 1024 * 1024 * 1024, used = total + weights;
      const why = st.kind === 'mla'
        ? 'MLA：每层每 token 只存 ' + st.c + ' 维潜变量 + ' + st.rope + ' 维位置分量 = ' + ((st.c + st.rope) * st.bytes) + ' 字节，与头数无关。'
        : (st.kind === 'mha' ? 'MHA' : 'GQA') + '：每层每 token 存 2（K 和 V）× ' + st.H + ' 头 × ' + st.d + ' 维 × ' + st.bytes + ' 字节 = ' + human(2 * st.H * st.d * st.bytes) + '。';
      side.innerHTML = '';
      side.append(
        h('div', { class: 'w-grid' },
          kv('每 token', human(perTok)), kv('每请求', human(perReq)), kv('KV 总量', human(total)),
          kv('权重 fp16', human(weights)), kv('权重 + KV', human(used)), kv(used > capB ? '超出' : '剩余', human(Math.abs(capB - used)))),
        h('div', { class: 'w-read' },
          h('b', {}, '账本'), why,
          h('div', { class: 'rs-fig-note' }, 'KV 占显存上限的 ' + fmt(total / capB * 100, 1) + '%'),
          bar(total / capB, total / capB > .6),
          h('div', { class: 'rs-fig-note' }, '权重占 ' + fmt(weights / capB * 100, 1) + '%'),
          bar(weights / capB),
          used > capB ? h('div', { class: 'rs-fig-note' }, '⚠ 权重 + KV 已超过显存上限：减并发、量化缓存，或换更小的模型。') : null));
    };
    render();
    m.append(body);
  };

  /* ───────── Roofline：这一步是访存受限还是算力受限 ───────── */
  W.roofline = (m) => {
    const st = { flops: 312, bw: 2039, B: 1, P: 8, wbytes: 2 };
    const plot = h('div', { class: 'w-plot' });
    const side = h('div', { class: 'w-side' });
    const render = () => {
      const P = st.P * 1e9, flops = 2 * P * st.B, bytes = P * st.wbytes;
      const peak = st.flops * 1e12, bw = st.bw * 1e9;
      const ridge = peak / bw, ai = flops / bytes;
      const tc = flops / peak, tm = bytes / bw, t = Math.max(tc, tm);
      const bound = ai < ridge ? '访存受限（等带宽）' : '算力受限（等算力）';
      // Fixed log scales cover all slider settings, including the 20,000 FLOP/B ridge.
      const X = v => 46 + Math.log10(v) * 72;
      const Y = v => 211 - (Math.log10(v) - 11) * 36;
      const svg = s('svg', { viewBox: '0 0 424 250', class: 'wsvg', role: 'img',
        'aria-label': 'Roofline：拐点 ' + fmt(ridge, 1) + ' FLOP/字节，当前' + bound });
      for (let i = 0; i <= 5; i++) {
        const x = X(10 ** i), y = Y(10 ** (11 + i));
        svg.append(
          s('path', { d: 'M46 ' + y + 'H406 M' + x + ' 31V211', class: 'gl' }),
          s('text', { x, y: 228, class: 'ts tc' }, ['1','10','100','1K','10K','100K'][i]),
          s('text', { x: 39, y: y + 4, class: 'ts te' }, ['0.1','1','10','100','1K','10K'][i]));
      }
      const rx = X(ridge), ry = Y(peak), px = X(ai), py = Y(flops / t);
      svg.append(
        s('path', { d: 'M46 31V211H406', class: 'axis' }),
        s('text', { x: 46, y: 16, class: 'ts td' }, '算力（TFLOP/s）'),
        s('text', { x: 407, y: 246, class: 'ts te td' }, '计算强度（FLOP/字节）'),
        s('path', { d: 'M46 ' + Y(bw) + 'L' + rx + ' ' + ry + 'H406', class: 'va' }),
        s('line', { x1: rx, y1: 211, x2: rx, y2: ry, class: 'lnd' }),
        s('text', { x: rx, y: ry - 13, class: 'ts tc' }, '拐点 ' + fmt(ridge, 1)),
        s('circle', { cx: px, cy: py, r: 5.5, class: 'mk-w' }),
        s('text', { x: px + 10, y: py + 13, class: 'ts tw' }, '当前点'));
      plot.innerHTML = '';
      plot.append(svg);
      side.innerHTML = '';
      side.append(
        h('div', { class: 'w-read' },
          h('b', {}, '这一步'),
          '批大小 ' + st.B + '：读 ' + human(bytes) + ' 权重，做 ' + (flops / 1e12).toFixed(2) + ' TFLOP。',
          h('br'),
          '访存要 ' + fmt(tm * 1e3, 2) + ' ms，算力要 ' + fmt(tc * 1e3, 2) + ' ms → 实际 ' + fmt(t * 1e3, 2) + ' ms，',
          h('em', {}, bound),
          h('br'),
          '吞吐 ≈ ' + fmt(st.B / t, 1) + ' token/s（每步 ' + st.B + ' 个 token）'),
        h('div', { class: 'rs-fig-note' }, '访存时间'), bar(tm / t),
        h('div', { class: 'rs-fig-note' }, '计算时间'), bar(tc / t));
    };
    m.append(h('div', { class: 'w-body' }, plot, h('div', { class: 'w-side' },
      row('算力 TFLOPS', slider(20, 2000, 1, st.flops, v => { st.flops = v; render(); })),
      row('带宽 GB/s', slider(100, 4000, 1, st.bw, v => { st.bw = v; render(); })),
      row('批大小', slider(1, 512, 1, st.B, v => { st.B = v; render(); })),
      row('参数量 (B)', slider(1, 70, 1, st.P, v => { st.P = v; render(); })),
      row('权重精度', select([['2', 'fp16（2 字节）'], ['1', 'fp8（1 字节）'], ['0.5', 'int4（0.5 字节）']], '2', v => { st.wbytes = +v; render(); })),
      h('div', { class: 'rs-fig-note' }, '参数是示例值：把算力和带宽换成你的卡，再拖批大小，看当前点什么时候越过拐点。')),
      side));
    render();
  };

  /* ───────── 投机解码：接受率、草稿长度与加速比 ───────── */
  W.specdec = (m) => {
    const st = { p: .8, g: 5, c: .15 };
    const side = h('div', { class: 'w-side wide' });
    const render = () => {
      const tau = (1 - Math.pow(st.p, st.g + 1)) / (1 - st.p);
      const round = 1 + st.g * st.c, perTok = round / tau, speed = 1 / perTok;
      const ps = [];
      for (let i = 1; i <= st.g; i++) ps.push('位置 ' + i + '：' + fmt(Math.pow(st.p, i) * 100, 0) + '%');
      const tau2 = (1 - Math.pow(st.p, st.g + 4)) / (1 - st.p), round2 = 1 + (st.g + 3) * st.c;
      side.innerHTML = '';
      side.append(
        h('div', { class: 'w-grid' },
          kv('平均接受长度 τ', fmt(tau, 2) + ' token'),
          kv('每轮耗时', fmt(round, 2) + ' 步'),
          kv('每 token 耗时', fmt(perTok, 3) + ' 步'),
          kv('加速比', fmt(speed, 2) + '×')),
        h('div', { class: 'w-read' },
          h('b', {}, '怎么读'),
          '草稿模型一次提 ' + st.g + ' 个 token，目标模型一次前向验证。位置 k 的草稿被接受的概率约 p^k：',
          h('div', { class: 'rs-fig-note' }, ps.join('　')),
          h('div', { class: 'rs-fig-note' }, '加速比 = τ /（1 + γ·c）。c 是草稿一步相对目标一步的耗时；c 越大、γ 越长，越容易白算。'),
          h('div', { class: 'rs-fig-note' }, '把 γ 拉到 ' + (st.g + 3) + '：τ 涨到 ' + fmt(tau2, 2) + '，每轮耗时涨到 ' + fmt(round2, 2) + ' 步，加速比变成 ' + fmt(tau2 / round2, 2) + '×。')));
    };
    m.append(h('div', { class: 'w-body' }, h('div', { class: 'w-side' },
      row('草稿接受率 p', slider(.3, .99, .01, st.p, v => { st.p = v; render(); })),
      row('草稿长度 γ', slider(1, 12, 1, st.g, v => { st.g = v; render(); })),
      row('草稿相对耗时 c', slider(.02, .6, .01, st.c, v => { st.c = v; render(); }))), side));
    render();
  };

  /* ───────── SVG 动画：进入视口时依次出现，可重播 ───────── */
  function initAnim(root = document) {
    const figs = $$('.fig[data-anim]', root).filter(f => !f.classList.contains('armed'));
    if (!figs.length) return;
    const io = new IntersectionObserver(entries => {
      for (const e of entries) {
        e.target.classList.toggle('in-view', e.isIntersecting);
        if (e.isIntersecting) e.target.classList.add('playing');
      }
    });
    figs.forEach(f => {
      f.classList.add('armed');
      f.append(h('button', { type: 'button', class: 'replay', onclick: () => { f.classList.remove('playing'); void f.offsetWidth; f.classList.add('playing'); } }, '↻ 重播'));
      io.observe(f);
    });
  }

  function initWidgets(root = document) {
    $$('[data-rwidget]', root).forEach(f => {
      if (f.dataset.mounted) return;
      f.dataset.mounted = '1';
      const mount = f.querySelector('.w-mount'), fn = W[f.dataset.rwidget];
      if (!fn) { mount.textContent = '未知组件：' + f.dataset.rwidget; return; }
      mount.textContent = '';
      try { fn(mount); } catch (e) { mount.textContent = '组件加载失败：' + e.message; console.error(e); }
    });
  }

  /* ───────── 已读标记（保存在本机浏览器） ───────── */
  const KEY = 'xhd.rs.v1';
  let st = {};
  try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* 本次访问内保留 */ }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch { /* ignore */ } };
  function initRead() {
    const root = $('[data-rs-topic]'), btn = $('#rs-read');
    if (!root) return;
    const paint = () => $$('[data-rs-link]').forEach(a => a.classList.toggle('read', !!st[a.dataset.rsLink]));
    paint();
    const progress = $('#rs-progress');
    if (progress) {
      const pages = $$('[data-rs-link]');
      const count = pages.filter(a => a.classList.contains('read')).length;
      progress.textContent = count ? '深入阅读　已读 ' + count + ' / ' + pages.length : '';
    }
    if (!btn) return;
    const k = btn.dataset.rsKey;
    const paintBtn = () => { const on = !!st[k]; btn.classList.toggle('on', on); btn.setAttribute('aria-pressed',on); btn.textContent = on ? '✓ 已读（点击取消）' : '标记已读'; };
    btn.onclick = () => {
      if (st[k]) delete st[k]; else st[k] = 1;
      save();
      paintBtn();
      paint();
    };
    paintBtn();
  }

  function restoreProgress() {
    try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch {}
    initRead();
  }
  window.addEventListener('pageshow', event => {
    if (event.persisted) restoreProgress();
  });
  window.addEventListener('storage', event => {
    if (event.key === KEY || event.key === null) restoreProgress();
  });
  const boot = () => { initAnim(); initWidgets(); initRead(); if (window.xhdFigures) window.xhdFigures(document); };
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', boot) : boot();
})();

(() => {
  const query = document.getElementById('group-q');
  if (!query) return;
  const compact = document.getElementById('rs-compact');
  const groups = [...document.querySelectorAll('.rs-group')];
  let previous;
  function filter(event) {
    if (query.dataset.composing || event.isComposing || previous === query.value) return;
    previous = query.value;
    const words = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let count = 0;
    for (const group of groups) {
      let hits = 0;
      const title = group.querySelector('h2').textContent;
      for (const li of group.querySelectorAll('.rs-pages > li')) {
        const text = (title + ' ' + li.textContent + ' ' + li.querySelector('[data-rs-link]').title).toLowerCase();
        li.hidden = !words.every(w=>text.includes(w));
        if (!li.hidden) hits++;
      }
      group.hidden = !hits;
      document.querySelector('.rail a[href="#'+group.id+'"]').closest('li').hidden = !hits;
      count += hits;
    }
    document.querySelector('#group-status').textContent = words.length ? '找到 ' + count + ' 节' : '';
  }
  compact.onclick = () => {
    const on = document.querySelector('.rs-topic').classList.toggle('compact');
    compact.setAttribute('aria-pressed',on);
    compact.textContent = on ? '显示摘要' : '收起摘要';
  };
  query.oninput = filter;
  document.querySelector('.group-filter').hidden = false;
  addEventListener('pageshow', filter);
})();

// Keep the source definitions and IDs unique. SVG <use> loses the site’s
// descendant styles in Chromium, so render a static copy of the visible shapes.
(() => {
  const nav = document.querySelector('.figure-index');
  if (!nav) return;
  for (const fig of document.querySelectorAll('.rs-page .prose figure.fig[id]')) {
    const svg = fig.querySelector(':scope > svg');
    const link = document.createElement('a');
    link.href = '#'+fig.id;
    const tile = document.createElement('span');
    tile.className = 'fig';
    tile.setAttribute('aria-hidden','true');
    const label = document.createElement('span');
    if (svg) {
      const copy = svg.cloneNode(true);
      copy.removeAttribute('id');
      copy.querySelectorAll('defs,style').forEach(el=>el.remove());
      copy.querySelectorAll('[id]').forEach(el=>el.removeAttribute('id'));
      tile.append(copy);
      label.textContent = svg.getAttribute('aria-label') || fig.querySelector('figcaption b')?.textContent || '图解';
    } else {
      tile.textContent = '互动演示';
      label.textContent = fig.querySelector('figcaption')?.lastChild?.textContent || '调整参数';
    }
    link.append(tile,label);
    nav.append(link);
  }
  nav.hidden = !nav.childElementCount;
})();
