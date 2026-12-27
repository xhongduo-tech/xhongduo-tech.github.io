/* 正文里的交互组件与动画：
 *   {{widget:名字|图注}}        → W[名字]（本文件下方注册）
 *   <div class="fx" data-steps="xa|说明;;xb|说明">$$ \htmlClass{xa}{…} $$</div>   → 公式逐步高亮
 *   <figure class="fig" data-anim>                                                   → SVG 进入视口时依次出现，可重播
 * 零依赖；颜色全部走 CSS 变量，明暗主题自动适配。
 */
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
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
  const fmt = (n, d = 1) => { const t = (+n).toFixed(d); return /^-0(\.0+)?$/.test(t) ? t.slice(1) : t; };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let UID = 0;

  /* ── 坐标平面：返回 svg、坐标变换 P、画箭头的工具 ── */
  function plane(w, hgt, ox, oy, sc, { grid = true } = {}) {
    const uid = ++UID;
    const svg = s('svg', { viewBox: `0 0 ${w} ${hgt}`, class: 'wsvg', role: 'img' });
    const defs = s('defs');
    for (const k of 'abwi') {
      defs.append(s('marker', { id: `m${uid}${k}`, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' },
        s('path', { class: 'mk-' + k, d: 'M0 0L10 5L0 10z' })));
    }
    svg.append(defs);
    const P = (x, y) => [ox + x * sc, oy - y * sc];
    if (grid) {
      for (let i = Math.ceil(-ox / sc); i <= Math.floor((w - ox) / sc); i++)
        svg.append(s('line', { x1: ox + i * sc, y1: 0, x2: ox + i * sc, y2: hgt, class: i ? 'gl' : 'axis' }));
      for (let j = Math.ceil((oy - hgt) / sc); j <= Math.floor(oy / sc); j++)
        svg.append(s('line', { x1: 0, y1: oy - j * sc, x2: w, y2: oy - j * sc, class: j ? 'gl' : 'axis' }));
    }
    const arrow = (cls, mkr) => s('line', { class: cls, 'marker-end': `url(#m${uid}${mkr})` });
    const setLine = (el, a, b) => { el.setAttribute('x1', a[0]); el.setAttribute('y1', a[1]); el.setAttribute('x2', b[0]); el.setAttribute('y2', b[1]); };
    const label = (txt, cls = '') => s('text', { class: cls }, txt);
    const at = (el, x, y) => { el.setAttribute('x', x); el.setAttribute('y', y); };
    return { svg, P, arrow, setLine, label, at, ox, oy, sc, w, h: hgt };
  }

  const slider = (min, max, step, val, on) => {
    const e = h('input', { type: 'range', min, max, step, value: val });
    e.addEventListener('input', () => on(+e.value));
    return e;
  };
  const btn = (txt, on, cls = 'wbtn') => h('button', { type: 'button', class: cls, onclick: on }, txt);
  const row = (lab, ...ctrl) => h('label', { class: 'w-row' }, h('span', { class: 'w-lab' }, lab), ...ctrl);

  /* 补间动画（reduce-motion 时直接跳到终点） */
  function tween(from, to, ms, on, done) {
    if (reduced) { on(to); done && done(); return; }
    const t0 = performance.now();
    let frame;
    const ease = t => t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / ms), e = ease(k);
      on(from.map((v, i) => v + (to[i] - v) * e));
      if (k < 1) frame = requestAnimationFrame(step);
      else done?.();
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }

  const W = {};
  function sliders(m, settings, draw) {
    const result = h('div', { class: 'lab-result', 'aria-live': 'polite' });
    const inputs = settings.map(([title, min, max, step, value]) => {
      const input = h('input', { type: 'range', min, max, step, value, 'aria-label': title });
      m.append(h('label', { class: 'lab-slider' }, title, input, h('output')));
      return input;
    });
    function update() {
      inputs.forEach(input => input.nextElementSibling.value = input.value);
      result.replaceChildren(draw(...inputs.map(i => +i.value)));
    }
    inputs.forEach(input => input.addEventListener('input', update));
    m.append(result);
    update();
  }
  // 与 1.1 的计分表和注意力实验共用同一组输入，顺序为图解、练习。
  const examples = [[1, 0], [1, 1], [0, 1], [2, 1]];
  W.books = m => sliders(m, [['每张图', 0, 4, 1, 1], ['每道题', 0, 4, 1, 1]], (a, b) => {
    const length = Math.hypot(a, b);
    const scores = examples.map(([x, y]) => a*x + b*y);
    const cosine = examples.map(([x, y], i) => length ? scores[i] / (length * Math.hypot(x, y)) : null);
    function cell(values, i, digits) {
      const value = values[i];
      if (value == null) return h('td', {}, '未定义');
      const label = fmt(value, digits);
      return h('td', {}, value === Math.max(...values) ? h('strong', {}, label + ' ★') : label);
    }
    return h('table', {}, h('thead', {}, h('tr', {}, ['书', '两项贡献', '点积', '余弦'].map(t => h('th', {}, t)))),
      h('tbody', {}, examples.map(([x, y], i) => h('tr', {},
        h('td', {}, 'ABCD'[i]), h('td', {}, (a*x) + ' + ' + (b*y)), cell(scores, i, 0), cell(cosine, i, 3)))));
  });
  W.gradient = m => sliders(m, [['图解 Δx', -0.5, 1, 0.01, 0.10], ['练习 Δy', -0.5, 1, 0.01, 0.06]], (dx, dy) => {
    const approx = 5 - 10*dx - 6*dy;
    const loss = (2*dx + dy - 2)**2 + (dx + dy - 1)**2;
    return h('div', { class: 'lab-stats' }, ['一阶估计', '实际损失', '两者相差'].map((label, i) =>
      h('div', {}, label, h('strong', {}, fmt([approx, loss, loss-approx][i], 4)))));
  });
  W.boxplot = m => sliders(m, [['末次耗时（秒）', 5, 25, 1, 23]], last => {
    const mean = (22 + last) / 9, end = last > 7 ? 5 : last;
    const x = t => 18 + 15*t;
    const svg = s('svg', { class: 'wsvg', viewBox: '0 0 416 124', role: 'img',
      'aria-label': '中间一半从 2 到 4 秒，中位数为 3 秒。两条须分别到 1 和 ' + end + ' 秒。' });
    const line = (a, b, y1, y2, color = 'var(--ink)') =>
      s('line', { x1: x(a), x2: x(b), y1, y2, stroke: color, 'stroke-width': 2 });
    svg.append(line(0, 25, 89, 89, 'var(--ink-line)'));
    for (let i = 0; i <= 25; i += 5)
      svg.append(line(i, i, 89, 94), s('text', { x:x(i), y:114, 'text-anchor':'middle', fill:'var(--ink)' }, i));
    svg.append(line(1, 2, 51, 51), line(4, end, 51, 51), line(1, 1, 41, 61), line(end, end, 41, 61),
      s('rect', { x:x(2), y:32, width:30, height:38, fill:'var(--acc)', 'fill-opacity':0.14, stroke:'var(--acc)' }),
      line(3, 3, 32, 70), line(mean, mean, 14, 28, 'var(--acc)'),
      s('circle', { cx:x(mean), cy:13, r:5, fill:'var(--acc)' }));
    if (last > 7) svg.append(s('circle', { cx:x(last), cy:51, r:5, fill:'none', stroke:'var(--ink)', 'stroke-width':2 }));
    return h('div', {}, svg, h('p', {}, '上方实心点是均值 ', h('strong', {}, fmt(mean, 2) + ' 秒'),
      '，箱内竖线是中位数 3 秒。', last > 7 ? '空心点是单列的 ' + last + ' 秒。' : '没有单列的观测值。'));
  });
  W.baseRate = m => sliders(m, [['首位展示次数', 0, 100, 1, 40]], first => {
    const a = 0.6 * first, b = 0.2 * (100 - first);
    return h('div', {},
      h('div', { class: 'lab-stats' }, ['首位点 D', '次位点 D', '总点击率'].map((label, i) =>
        h('div', {}, label, h('strong', {}, fmt([a, b, a + b][i], 1) + (i === 2 ? '%' : ' 次'))))),
      h('p', {}, '已知点了 D，D 在首位的概率为 ' + fmt(100*a/(a+b), 1) + '%。' +
        (first === 25 ? '两个位置一样可能。' : '更可能排在第' + (first > 25 ? '一' : '二') + '位。')));
  });
  W.roundStep = m => sliders(m, [['指数 k', 5, 28, 1, 12]], k => {
    // 1 - 2^(-k) is in [0.5,1). The first midpoint rounds to the even endpoint 1.
    const step = 2**(-k);
    return h('div', {}, h('p', {}, '从 1 减去 2 的负 ' + k + ' 次方，改动约为 ' + step.toPrecision(4) + '。'),
      h('div', { class: 'lab-stats' }, ['BF16', 'FP16', 'FP32'].map((name, i) =>
        h('div', {}, name, h('strong', {}, k <= [8, 11, 24][i] ? '变小' : '仍为 1')))),
      h('p', {}, '按最近值舍入，正好居中时选末位为偶数的结果。'));
  });
  W.repeatLoss = m => sliders(m, [['预测重复概率 (%)', 1, 99, 1, 90]], percent => {
    const loss = q => -0.75*Math.log2(q) - 0.25*Math.log2(1-q);
    const ce = loss(percent/100), extra = ce - loss(0.75);
    return h('div', {}, h('div', { class:'lab-stats' },
      ['每字 bit', '多付 bit', '困惑度'].map((label, i) =>
        h('div', {}, label, h('strong', {}, fmt([ce, extra, 2**ce][i], 3))))),
      h('p', {}, percent === 50 ? '平手。两个按键各占一半。' :
        (percent > 50 ? '猜重复，答对 6 次。' : '猜切换，答对 2 次。') +
        (percent === 75 ? '正好吻合这张表。' : '试试把滑块移到 75%。')));
  });
  W.penalty = m => sliders(m, [['生成 A (%)', 1, 99, 1, 80], ['系数 β', 0, 3, 0.1, 1]], (percent, beta) => {
    const p = percent / 100;
    const kl = p * Math.log(2*p) + (1-p) * Math.log(2*(1-p));
    return h('div', { class: 'lab-stats' }, ['平均奖励', 'KL', '扣分后目标'].map((label, i) =>
      h('div', {}, label, h('strong', {}, fmt([1+p, kl, 1+p-beta*kl][i], 3)))));
  });

  W.weekly = m => {
    const half = h('input', { type: 'checkbox' });
    const swap = h('input', { type: 'checkbox' });
    const chart = h('div', { class: 'weekly-chart' });
    const out = h('output', { 'aria-live': 'polite' });
    const render = () => {
      const unit = half.checked ? 5 : 10;
      const labels = swap.checked ? ['第二周', '第一周'] : ['第一周', '第二周'];
      chart.replaceChildren(h('b', {}, 'D104 · 每格 ' + unit + ' 道'),
        ...labels.map((label, i) => h('div', {}, label,
          h('span', { role: 'img', 'aria-label': (4+i) + ' 格' },
            Array.from({ length: 4+i }, () => h('i'))))));
      out.value = '第二周比第一周' + (swap.checked ? '少' : '多') + '做了 ' + unit + ' 道。';
    };
    m.classList.add('lab-demo');
    m.append(h('div', { class: 'switches' }, h('label', {}, half, ' 每格减半'),
      h('label', {}, swap, ' 交换周次')), chart, out);
    m.addEventListener('change', render);
    render();
  };

  W.attention = m => {
    const x = examples;
    const pos = h('select', {}, x.map((_, i) => h('option', { value: i }, i)));
    pos.value = '1';
    const causal = h('input', { type: 'checkbox', checked: '' });
    const scale = h('input', { type: 'checkbox', checked: '' });
    const scores = h('div', { class: 'raw-scores' });
    const bars = x.map(() => h('meter', { min: 0, max: 1 }));
    const labels = x.map(() => h('span'));
    const out = h('output', { 'aria-live': 'polite' });
    const render = () => {
      const i = +pos.value, q = x[i];
      const raw = x.map(([a, b]) => a*q[0] + b*q[1]);
      scores.textContent = '原始点积  (' + raw.join(', ') + ')';
      const z = raw.map((score, j) => causal.checked && j > i ? -Infinity :
        score / (scale.checked ? Math.SQRT2 : 1));
      const e = z.map(v => Math.exp(v - Math.max(...z)));
      const sum = e.reduce((a,b) => a+b);
      const y = [0, 0];
      e.forEach((v,j) => {
        const w = v / sum;
        bars[j].value = w;
        labels[j].textContent = v ? (100*w).toFixed(1)+'%' : '已遮挡';
        x[j].forEach((a,k) => { y[k] += w*a; });
      });
      out.textContent = '输出向量  (' + y.map(a => a.toFixed(3)).join(', ') + ')';
    };
    m.classList.add('lab-demo');
    m.append(h('div', { class: 'switches' }, h('label', {}, '查询位置 ', pos),
      h('label', {}, causal, ' 因果掩码'), h('label', {}, scale, ' 缩放')), scores,
      ...bars.map((bar,j) => h('label', { class:'weight' }, '键 '+j, bar, labels[j])), out);
    m.addEventListener('change', render);
    render();
  };

  W.cosine = m => {
    const angle = slider(0, 180, 1, 60, draw);
    const length = slider(0, 4, .1, 2, draw);
    const out = h('output', { 'aria-live': 'polite' });
    const { svg, P, arrow, setLine } = plane(360, 205, 180, 180, 39);
    const a = arrow('vb','b'), b = arrow('vb2','w');
    const foot = s('path', { class: 'lnd' });
    setLine(a, P(0,0), P(1,0));
    svg.append(foot, a, b);
    svg.setAttribute('aria-label', '固定单位向量与可调向量的夹角和投影');
    function draw() {
      const rad = angle.value * Math.PI / 180, r = +length.value;
      const x = r * Math.cos(rad), y = r * Math.sin(rad);
      setLine(b, P(0,0), P(x,y));
      b.style.display = r ? '' : 'none';
      foot.setAttribute('d', 'M'+P(x,y)+'L'+P(x,0));
      out.textContent = '长度 '+fmt(r)+' · '+(r ? angle.value+'°' : '方向未定义')+
        ' · 点积 '+fmt(x,2)+' · 余弦 '+(r ? fmt(Math.cos(rad),2) : '未定义');
    }
    m.classList.add('lab-demo');
    m.append(svg, h('div', { class:'switches' }, h('label', {}, '夹角 ', angle), h('label', {}, '长度 ', length)), out);
    draw();
  };


  /* ───────── 向量：拖动箭头尖端，看长度 / 方向 / 夹角 ───────── */
  W.vec2d = (m) => {
    const st = { x: 3, y: 2 };
    const pl = plane(380, 300, 190, 150, 34);
    const { svg, P } = pl;
    const px = s('line', { class: 'lnd' }), py = s('line', { class: 'lnd' });
    const arc = s('path', { class: 'ln' });
    const av = pl.arrow('va', 'a'), au = pl.arrow('vb', 'b');
    const tip = s('circle', { r: 11, class: 'handle' });
    // 只有箭头尖端响应单指拖动，留出其余绘图区供浏览器滚动和缩放。
    // 使用 HTML 命中区。部分浏览器会忽略 SVG 子图元上的 touch-action。
    const hit = h('span', { class: 'vector-hit', 'aria-hidden': 'true' });
    const lv = pl.label('', 'ta'), lu = pl.label('û', 'tb'), lt = pl.label('θ', 'tb');
    svg.append(px, py, arc, av, au, tip, lv, lu, lt);
    let stop;

    const out = h('div', { class: 'w-read' });
    const sx = slider(-4.5, 4.5, .1, st.x, v => { stop?.(); set(v, st.y); });
    const sy = slider(-4, 4, .1, st.y, v => { stop?.(); set(st.x, v); });
    const presets = [['(3, 2)', 3, 2], ['(4, 0)', 4, 0], ['(0, 3)', 0, 3], ['(−3, 2)', -3, 2], ['(3, 4)', 3, 4], ['(0, 0)', 0, 0]];
    const side = h('div', { class: 'w-side' },
      row('x', sx), row('y', sy), out,
      h('div', { class: 'w-presets' }, presets.map(([t, x, y]) => btn(t, () => {
        stop?.();
        stop = tween([st.x, st.y], [x, y], 450, ([a, b]) => set(a, b));
      }))));
    const plot = h('div', { class:'vector-plot' }, svg, hit);
    m.append(h('div', { class: 'w-body' }, h('div', { class: 'w-plot' }, plot), side));

    function set(x, y) {
      st.x = clamp(Math.round(x * 10) / 10, +sx.min, +sx.max);
      st.y = clamp(Math.round(y * 10) / 10, +sy.min, +sy.max);
      sx.value = st.x; sy.value = st.y; render();
    }
    function render() {
      const { x, y } = st, L = Math.hypot(x, y), o = P(0, 0), t = P(x, y);
      pl.setLine(av, o, t);
      tip.setAttribute('cx', t[0]); tip.setAttribute('cy', t[1]);
      hit.style.left = 100 * t[0] / pl.w + '%';
      hit.style.top = 100 * t[1] / pl.h + '%';
      svg.setAttribute('aria-label', `向量 (${fmt(x)}, ${fmt(y)})，长度 ${fmt(L,2)}。可用下方的 x、y 滑块调整。`);
      pl.setLine(px, t, [t[0], o[1]]); pl.setLine(py, t, [o[0], t[1]]);
      const left = t[0] > 245;
      lv.setAttribute('text-anchor', left ? 'end' : 'start');
      pl.at(lv, t[0] + (left ? -14 : 14), t[1] < 25 ? t[1] + 22 : t[1] - 10); lv.textContent = `v = (${fmt(x)}, ${fmt(y)})`;
      if (L > 1e-6) {
        const ux = x / L, uy = y / L, th = Math.atan2(y, x), r = 28, u = P(ux, uy);
        pl.setLine(au, o, u); au.style.visibility = 'visible';
        arc.setAttribute('d', `M${o[0] + r} ${o[1]} A${r} ${r} 0 0 ${th >= 0 ? 0 : 1} ${o[0] + r * Math.cos(th)} ${o[1] - r * Math.sin(th)}`);
        pl.at(lu, u[0] + 8, u[1] + 16); pl.at(lt, o[0] + 34 * Math.cos(th / 2) - 4, o[1] - 34 * Math.sin(th / 2) + 5);
        lu.textContent = 'û'; lt.textContent = 'θ';
        const squared = n => n < 0 ? `(${fmt(n)})²` : `${fmt(n)}²`;
        out.innerHTML = `<div><b>长度</b> ‖v‖ = √(${squared(x)} + ${squared(y)}) = √${fmt(x * x + y * y, 2)} = <em>${fmt(L, 2)}</em></div>
          <div><b>方向</b> û = v / ‖v‖ = (${fmt(ux, 2)}, ${fmt(uy, 2)})</div>
          <div><b>验算</b> ‖û‖ = ${fmt(Math.hypot(ux, uy), 2)}（单位向量长度恒为 1）</div>
          <div><b>夹角</b> θ = ${fmt(th * 180 / Math.PI)}°</div>`;
      } else {
        au.style.visibility = 'hidden'; arc.setAttribute('d', ''); lu.textContent = ''; lt.textContent = '';
        out.innerHTML = '<div><b>长度</b> ‖v‖ = 0</div><div><b>方向</b> 零向量不能除以自身长度，单位向量和夹角均无定义。</div>';
      }
    }
    let drag;
    hit.addEventListener('pointerdown', e => {
      if (!e.isPrimary || e.button !== 0) return;
      stop?.();
      drag = { id:e.pointerId, x:st.x, y:st.y, startX:e.clientX, startY:e.clientY,
               scale:svg.getScreenCTM().a * pl.sc };
      hit.setPointerCapture(e.pointerId);
      tip.classList.add('drag');
    });
    hit.addEventListener('pointermove', e => {
      if (drag?.id !== e.pointerId) return;
      set(drag.x + (e.clientX - drag.startX) / drag.scale,
          drag.y - (e.clientY - drag.startY) / drag.scale);
    });
    function release(e) {
      if (drag?.id !== e.pointerId) return;
      drag = null;
      tip.classList.remove('drag');
    }
    for (const event of ['pointerup','pointercancel','lostpointercapture']) hit.addEventListener(event, release);
    render();
  };

  /* ───────── 矩阵 = 把平面搬走：改四个数，看整个网格怎么变 ───────── */
  W.linmap = (m) => {
    const M = [1, 0, 0, 1];            // [a, b; c, d]
    const pl = plane(400, 320, 200, 160, 34);
    pl.svg.setAttribute('aria-label', '线性变换后两条基向量与坐标网格的形状');
    const { svg, P } = pl;
    const A = (x, y) => P(M[0] * x + M[1] * y, M[2] * x + M[3] * y);
    const lines = [];
    for (let i = -6; i <= 6; i++) for (const kind of ['v', 'h']) {
      const l = s('line', { class: 'tg' + (i === 0 ? ' tg0' : '') }); lines.push([l, kind, i]); svg.append(l);
    }
    const sq0 = s('polygon', { class: 'sq0' }), sq = s('polygon', { class: 'cw sq' });
    const a1 = pl.arrow('va', 'a'), a2 = pl.arrow('vb2', 'w');
    const l1 = pl.label('Ae₁', 'ta ts'), l2 = pl.label('Ae₂', 'tw ts');
    svg.append(sq0, sq, a1, a2, l1, l2);
    sq0.setAttribute('points', [[0, 0], [1, 0], [1, 1], [0, 1]].map(p => P(...p).join(',')).join(' '));

    const out = h('div', { class: 'w-read' });
    const names = ['a', 'b', 'c', 'd'];
    const inputs = names.map((n, i) => slider(-2, 2, .05, M[i], v => { M[i] = v; render(); }));
    const mat = h('div', { class: 'w-mat' });
    const presets = [['单位', [1, 0, 0, 1]], ['放大', [1.5, 0, 0, 1.5]], ['拉伸', [2, 0, 0, .5]], ['旋转 30°', [.87, -.5, .5, .87]],
      ['剪切', [1, .8, 0, 1]], ['镜像', [-1, 0, 0, 1]], ['压扁', [1, 1, .5, .5]], ['投影到 x 轴', [1, 0, 0, 0]]];
    const side = h('div', { class: 'w-side' },
      mat,
      ...names.map((n, i) => row(n, inputs[i])),
      h('div', { class: 'w-presets' }, presets.map(([t, v]) => btn(t, () => tween(M.slice(), v, 600, nv => { nv.forEach((x, i) => { M[i] = x; inputs[i].value = x; }); render(); })))),
      out);
    m.append(h('div', { class: 'w-body' }, h('div', { class: 'w-plot' }, svg), side));

    function render() {
      const [a, b, c, d] = M;
      for (const [l, kind, i] of lines) {
        const p = kind === 'v' ? [A(i, -7), A(i, 7)] : [A(-7, i), A(7, i)];
        l.setAttribute('x1', p[0][0]); l.setAttribute('y1', p[0][1]); l.setAttribute('x2', p[1][0]); l.setAttribute('y2', p[1][1]);
      }
      sq.setAttribute('points', [[0, 0], [1, 0], [1, 1], [0, 1]].map(p => A(...p).join(',')).join(' '));
      const o = P(0, 0), e1 = A(1, 0), e2 = A(0, 1);
      pl.setLine(a1, o, e1); pl.setLine(a2, o, e2);
      pl.at(l1, e1[0] + 6, e1[1] + 16); pl.at(l2, e2[0] + 6, e2[1] - 6);
      const det = a * d - b * c;
      mat.innerHTML = `<table class="mtx"><tr><td>${fmt(a, 2)}</td><td>${fmt(b, 2)}</td></tr><tr><td>${fmt(c, 2)}</td><td>${fmt(d, 2)}</td></tr></table>
        <div class="mtx-note">A = [[a, b], [c, d]]<br><span class="ta">第 1 列 (${fmt(a, 2)}, ${fmt(c, 2)})</span> = e₁ 的去向<br><span class="tw">第 2 列 (${fmt(b, 2)}, ${fmt(d, 2)})</span> = e₂ 的去向</div>`;
      const msg = Math.abs(det) < .03 ? '整个平面被<b>压扁</b>成一条线（或一个点）——信息丢失，无法还原。'
        : det < 0 ? '方向被<b>翻转</b>（镜像）；面积放大 |det| 倍。' : '方向保持；面积放大 det 倍；不丢信息，可还原。';
      out.innerHTML = `<div><b>行列式</b> det = ad − bc = <em>${fmt(det, 2)}</em>（单位正方形面积的变化倍数）</div><div>${msg}</div>`;
    }
    render();
  };

  /* ───────── A·x = x₁·(第1列) + x₂·(第2列)：首尾相接 ───────── */
  W.colcomb = (m) => {
    const Acol = [[2, 0], [1, 1.5]];
    const st = { x1: 1.5, x2: 1 };
    const pl = plane(440, 300, 70, 235, 38);
    pl.svg.setAttribute('aria-label', '两列向量分别缩放，首尾相接得到矩阵与向量的乘积');
    const { svg, P } = pl;
    const s1 = pl.arrow('vb', 'b'), s2 = pl.arrow('vb2', 'w'), res = pl.arrow('va', 'a');
    const g1 = s('line', { class: 'lnd' }), g2 = s('line', { class: 'lnd' });
    const t1 = pl.label('x₁·第1列', 'tb ts'), t2 = pl.label('x₂·第2列', 'tw ts'), tr = pl.label('A·x', 'ta');
    svg.append(g1, g2, s1, s2, res, t1, t2, tr);
    const out = h('div', { class: 'w-read' });
    const sx1 = slider(-1, 3, .1, st.x1, v => { st.x1 = v; render(); }), sx2 = slider(-1, 3, .1, st.x2, v => { st.x2 = v; render(); });
    let busy = false;
    const demo = btn('▶ 演示：先走第 1 列，再走第 2 列', () => {
      if (busy) return; busy = true;
      tween([st.x1, st.x2], [0, 0], 300, ([a, b]) => { st.x1 = a; st.x2 = b; sync(); }, () =>
        tween([0, 0], [2, 0], 900, ([a, b]) => { st.x1 = a; st.x2 = b; sync(); }, () =>
          tween([2, 0], [2, 1.5], 900, ([a, b]) => { st.x1 = a; st.x2 = b; sync(); }, () => { busy = false; })));
    });
    const side = h('div', { class: 'w-side' }, h('div', { class: 'mtx-note' }, 'A = [[2, 1], [0, 1.5]]　第 1 列 (2, 0)，第 2 列 (1, 1.5)'),
      row('x₁', sx1), row('x₂', sx2), demo, out);
    m.append(h('div', { class: 'w-body' }, h('div', { class: 'w-plot' }, svg), side));
    function sync() { sx1.value = st.x1; sx2.value = st.x2; render(); }
    function render() {
      const { x1, x2 } = st;
      const o = P(0, 0), p1 = P(x1 * Acol[0][0], x1 * Acol[0][1]), p2 = P(x1 * Acol[0][0] + x2 * Acol[1][0], x1 * Acol[0][1] + x2 * Acol[1][1]);
      pl.setLine(s1, o, p1); pl.setLine(s2, p1, p2); pl.setLine(res, o, p2);
      pl.setLine(g1, p2, [p2[0], o[1]]); pl.setLine(g2, p2, [o[0], p2[1]]);
      pl.at(t1, (o[0] + p1[0]) / 2 - 10, (o[1] + p1[1]) / 2 + 18);
      pl.at(t2, (p1[0] + p2[0]) / 2 + 8, (p1[1] + p2[1]) / 2 - 6);
      pl.at(tr, p2[0] + 8, p2[1] - 8);
      const r = [x1 * 2 + x2 * 1, x1 * 0 + x2 * 1.5];
      out.innerHTML = `<div class="mono">${fmt(x1)}·(2, 0) + ${fmt(x2)}·(1, 1.5)</div><div class="mono">= (${fmt(x1 * 2)}, 0) + (${fmt(x2)}, ${fmt(x2 * 1.5)})</div><div class="mono"><b>= (${fmt(r[0])}, ${fmt(r[1])})</b></div>
        <div class="muted">拖动 x₁、x₂：蓝色箭头是第 1 列的 x₁ 倍，黄色接在它后面是第 2 列的 x₂ 倍，绿色就是 A·x。</div>`;
    }
    render();
  };

  /* ───────── 转置：每个格子从 (i, j) 飞到 (j, i) ───────── */
  W.transpose = (m) => {
    const R = 3, C = 4, cs = 46, g = 4, step = cs + g;
    const svg = s('svg', { viewBox: '0 0 340 230', class: 'wsvg' });
    const cells = [];
    const cls = ['cb', 'cw', 'ca'];
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
      const v = i * C + j + 1, hl = i === 1 && j === 2;
      const gg = s('g', { class: 'tcell' + (hl ? ' hl' : '') },
        s('rect', { width: cs, height: cs, rx: 3, class: cls[i] }), s('text', { x: cs / 2, y: cs / 2 + 5, class: 'tc tb' }, v));
      cells.push({ g: gg, i, j }); svg.append(gg);
    }
    const lab = s('text', { x: 170, y: 218, class: 'tb tc' });
    svg.append(lab);
    let T = false;
    const info = h('div', { class: 'w-read' });
    const place = () => {
      const w = (T ? R : C) * step - g, hh = (T ? C : R) * step - g, x0 = 170 - w / 2, y0 = (206 - hh) / 2;
      cells.forEach(({ g: gg, i, j }) => { const [r, c] = T ? [j, i] : [i, j]; gg.style.transform = `translate(${x0 + c * step}px, ${y0 + r * step}px)`; });
      lab.textContent = T ? 'Aᵀ　shape (4, 3)' : 'A　shape (3, 4)';
      info.innerHTML = T ? '<div>第 <b>2</b> 行第 <b>3</b> 列的 7，搬到了第 <b>3</b> 行第 <b>2</b> 列：<b>(Aᵀ)₃₂ = A₂₃ = 7</b></div><div class="muted">原来的<b>行</b>变成了<b>列</b>（颜色没变，方向变了）。</div>'
        : '<div>A 是 3 行 4 列：<b>A₂₃ = 7</b>（第 2 行第 3 列）。点「转置」看它飞到哪里。</div>';
      btnT.textContent = T ? '↺ 还原' : '⇄ 转置';
    };
    const btnT = btn('⇄ 转置', () => { T = !T; place(); });
    m.append(h('div', { class: 'w-body' }, h('div', { class: 'w-plot' }, svg), h('div', { class: 'w-side' }, btnT, info)));
    place();
  };

  /* ───────── 广播：输入两个 shape，逐轴检查 ───────── */
  W.shapecalc = (m) => {
    const ia = h('input', { type: 'text', value: '(2, 5, 8)', spellcheck: 'false', 'aria-label': 'shape A' });
    const ib = h('input', { type: 'text', value: '(8,)', spellcheck: 'false', 'aria-label': 'shape B' });
    const out = h('div', { class: 'w-read bc' });
    const parse = (t) => {
      const body = t.replace(/[()\[\]\s]/g, '');
      if (body === '') return [];
      const v = body.split(',').filter(x => x !== '').map(Number);
      return v.every(n => Number.isSafeInteger(n) && n >= 0) ? v : null;
    };
    const presets = [['(3,1) + (1,4)', '(3, 1)', '(1, 4)'], ['激活 + 偏置', '(2, 5, 8)', '(8,)'], ['分数 + 掩码', '(2, 4, 5, 5)', '(5, 5)'],
      ['(3,) + (3,1)', '(3,)', '(3, 1)'], ['(4,1,5) + (3,1)', '(4, 1, 5)', '(3, 1)'], ['空批次', '(0, 3)', '(1, 3)'], ['(2,3) + (4,)', '(2, 3)', '(4,)']];
    m.append(h('div', { class: 'w-side wide' },
      h('div', { class: 'bc-in' }, row('A 的 shape', ia), row('B 的 shape', ib)),
      h('div', { class: 'w-presets' }, presets.map(([t, a, b]) => btn(t, () => { ia.value = a; ib.value = b; render(); }))), out));
    ia.addEventListener('input', render); ib.addEventListener('input', render);
    function render() {
      const A = parse(ia.value), B = parse(ib.value);
      if (!A || !B) { out.innerHTML = '<div class="bad">请输入形如 (2, 5, 8) 的 shape（非负整数，用逗号分隔）。</div>'; return; }
      const n = Math.max(A.length, B.length);
      const ax = i => A[A.length - n + i], bx = i => B[B.length - n + i];
      let ok = true; const res = [], tag = [];
      for (let i = 0; i < n; i++) {
        const a = ax(i), b = bx(i);
        if (a === undefined) { res.push(b); tag.push(['pad', 'A 缺这一轴，当作 1']); }
        else if (b === undefined) { res.push(a); tag.push(['pad', 'B 缺这一轴，当作 1']); }
        else if (a === b) { res.push(a); tag.push(['ok', '相等']); }
        else if (a === 1 || b === 1) { const target = a === 1 ? b : a; res.push(target); tag.push(['str', `${a === 1 ? 'A' : 'B'} 适配 1 → ${target}`]); }
        else { ok = false; res.push('✗'); tag.push(['bad', `${a} ≠ ${b}，都不是 1`]); }
      }
      const cell = (v, c = '') => `<td class="${c}">${v === undefined ? '·' : v}</td>`;
      const tr = (name, f) => `<tr><th>${name}</th>${Array.from({ length: n }, (_, i) => f(i)).join('')}</tr>`;
      out.innerHTML = `<table class="bct"><tr><th></th>${Array.from({ length: n }, (_, i) => `<th class="ax">轴 ${i - n}</th>`).join('')}</tr>
        ${tr('A', i => cell(ax(i)))}${tr('B', i => cell(bx(i)))}${tr('结果', i => cell(res[i], 'r ' + tag[i][0]))}${tr('说明', i => `<td class="why ${tag[i][0]}">${tag[i][1]}</td>`)}</table>
        <div class="${ok ? 'good' : 'bad'}">${ok ? `✓ 可以广播，结果 shape = (${res.join(', ')}${res.length === 1 ? ',' : ''})` : '✗ 不能广播：NumPy / PyTorch 会报 shape 不匹配的错误'}</div>
        <div class="muted">「·」表示这个 shape 不够长，从左边补 1。从右往左，逐轴比较。</div>`;
    }
    render();
  };

  /* ───────── shape → 元素个数 → 显存：看 T 翻倍时谁在爆炸 ───────── */
  W.shapeexp = (m) => {
    const pick = (opts, val, on) => { const e = h('select', {}, opts.map(o => h('option', { value: o, ...(o === val ? { selected: '' } : {}) }, o))); e.addEventListener('change', () => on(+e.value)); return e; };
    const st = { B: 1, T: 4096, D: 4096, H: 32 };
    const out = h('div', { class: 'w-read' });
    m.append(h('div', { class: 'w-side wide' },
      h('div', { class: 'bc-in' },
        row('B (batch)', pick([1, 2, 4, 8, 16, 32], 1, v => { st.B = v; render(); })),
        row('T (seq)', pick([128, 512, 2048, 4096, 8192, 32768, 131072], 4096, v => { st.T = v; render(); })),
        row('D (hidden)', pick([768, 1024, 2048, 4096, 8192], 4096, v => { st.D = v; render(); })),
        row('H (头数)', pick([8, 16, 32, 64], 32, v => { st.H = v; render(); }))), out));
    const human = (b) => { const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB']; let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; } return `${b >= 100 ? b.toFixed(0) : b.toFixed(1)} ${u[i]}`; };
    const bar = (b) => `${clamp((Math.log10(b) - 3) / 10 * 100, 2, 100)}%`;
    function render() {
      const { B, T, D, H } = st;
      const hid = B * T * D, sc = B * H * T * T;
      out.innerHTML = `<div class="shp"><span>隐藏状态</span><code>(${B}, ${T}, ${D})</code> = ${hid.toLocaleString()} 个数 · fp16 <b>${human(hid * 2)}</b>
          <div class="bar"><i style="width:${bar(hid * 2)}"></i></div></div>
        <div class="shp"><span>注意力分数</span><code>(${B}, ${H}, ${T}, ${T})</code> = ${sc.toLocaleString()} 个数 · fp16 <b>${human(sc * 2)}</b>
          <div class="bar hot"><i style="width:${bar(sc * 2)}"></i></div></div>
        <div class="muted">条形图是对数刻度（每格 ×10）。把 T 调大一档：隐藏状态按 T 线性增长，注意力分数按 T² 增长——朴素注意力在长上下文里先爆的就是它。</div>`;
    }
    render();
  };

  /* ───────── 公式逐步高亮（.fx） ───────── */
  function initFx(root = document) {
    $$('.fx', root).forEach(box => {
      if (box.dataset.fxBound) return;
      box.dataset.fxBound = '1';
      const steps = (box.dataset.steps || '').split(';;').map(x => x.trim()).filter(Boolean).map(x => { const [c, ...t] = x.split('|'); return { cls: c.split('+'), text: t.join('|') }; });
      if (!steps.length) return;
      const cap = h('div', { class: 'fx-cap' });
      let i = -1, timer = null;
      const stop = () => { clearInterval(timer); timer = null; play.textContent = '▶ 演示'; };
      const show = (k) => {
        i = clamp(k, -1, steps.length - 1);
        $$('.fx-on', box).forEach(e => e.classList.remove('fx-on'));
        box.classList.toggle('fx-active', i >= 0);
        if (i >= 0) {
          steps[i].cls.forEach(c => $$('.' + c, box).forEach(e => e.classList.add('fx-on')));
          cap.innerHTML = `<b>${i + 1}/${steps.length}</b>　${steps[i].text}`;
        } else cap.textContent = '点「演示」，或用 ◀ ▶ 一步一步看这个公式。';
      };
      const play = btn('▶ 演示', () => {
        if (timer) { stop(); return; }
        if (i >= steps.length - 1) show(-1);
        play.textContent = '❚❚ 暂停';
        const tick = () => { if (i >= steps.length - 1) { stop(); return; } show(i + 1); };
        tick(); timer = setInterval(tick, 2200);
      }, 'wbtn');
      const prev = btn('◀', () => { stop(); show(i - 1); }, 'wbtn'), next = btn('▶', () => { stop(); show(i + 1); }, 'wbtn'), reset = btn('↺', () => { stop(); show(-1); }, 'wbtn');
      box.append(h('div', { class: 'fx-bar' }, play, prev, next, reset, cap));
      show(-1);
    });
  }

  /* ───────── SVG 动画：进入视口时依次出现，可重播 ───────── */
  function initAnim(root = document) {
    const figs = $$('.fig[data-anim]', root).filter(f => !f.classList.contains('armed'));
    if (!figs.length) return;
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('playing'); io.unobserve(e.target); } }), { threshold: .3 });
    figs.forEach(f => {
      f.classList.add('armed');
      f.append(h('button', { type: 'button', class: 'replay', onclick: () => { f.classList.remove('playing'); void f.offsetWidth; f.classList.add('playing'); } }, '↻ 重播'));
      io.observe(f);
    });
  }

  function initWidgets(root = document) {
    $$('.fig.widget', root).forEach(f => {
      if (f.dataset.mounted) return;
      f.dataset.mounted = '1';
      const mount = f.querySelector('.w-mount'), fn = W[f.dataset.widget];
      if (!fn) { mount.textContent = `未知组件：${f.dataset.widget}`; return; }
      mount.textContent = '';
      try { fn(mount); } catch (e) { mount.textContent = '组件加载失败：' + e.message; console.error(e); }
    });
  }

  window.xhdMountWidgets = initWidgets;
  const boot = () => { initWidgets(); initAnim(); window.xhdFigures?.(document); };
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', boot) : boot();
  window.addEventListener('load', () => initFx());   // 等 KaTeX 渲染完再绑定公式动画
  // 全屏阅读器把别的小节的正文塞进来之后，调用它给新内容挂上交互组件 / 动画 / 公式步进（需先渲染 KaTeX）
  window.xhdEnhance = (root) => { initWidgets(root); initAnim(root); initFx(root); };
})();
