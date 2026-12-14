/* 首页：阅读热力图（GitHub 贡献图风格）+ 知识拓扑（部分之间的先修连线） */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const pad = n => String(n).padStart(2, '0');
  const iso = d => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const WD = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
  const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  /* ── 共用提示框 ── */
  const tip = document.createElement('div');
  tip.className = 'tip'; tip.hidden = true; document.body.appendChild(tip);
  function showTip(el, html) {
    tip.innerHTML = html; tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    const x = Math.min(Math.max(8, r.left + r.width / 2 - t.width / 2), innerWidth - t.width - 8);
    const y = r.top - t.height - 8 < 8 ? r.bottom + 8 : r.top - t.height - 8;
    tip.style.transform = `translate(${x}px, ${y}px)`;
  }
  const hideTip = () => { tip.hidden = true; };

  /* ───────── 阅读热力图 ───────── */
  function heatmap() {
    const grid = $('#act-grid');
    if (!grid) return;
    let act = {};
    try { act = JSON.parse(localStorage.getItem('xhd.act.v1')) || {}; } catch { /* ignore */ }
    const count = k => (act[k] ? act[k].length : 0);

    const today = new Date(); today.setHours(0, 0, 0, 0);
    const first = new Date(today); first.setDate(first.getDate() - today.getDay() - 52 * 7);   // 53 列，周日起
    const todayKey = iso(today);
    const level = n => (n === 0 ? 0 : n === 1 ? 1 : n <= 3 ? 2 : n <= 6 ? 3 : 4);

    let html = '', axis = '', lastMonth = -1, total = 0, active = 0;
    const days = [];
    for (let i = 0; i < 53 * 7; i++) {
      const d = new Date(first); d.setDate(first.getDate() + i);
      const k = iso(d), n = count(k);
      if (d > today) { html += '<i class="c future"></i>'; continue; }
      total += n; if (n) active++;
      days.push([k, n]);
      html += `<i class="c l${level(n)}${k === todayKey ? ' today' : ''}" data-d="${k}" data-n="${n}" data-w="${d.getDay()}"></i>`;
      if (d.getDay() === 0 && d.getMonth() !== lastMonth) {    // 月份变了的那一列标月份；首列太挤则跳过
        const col = i / 7;
        if (col >= 2 || d.getDate() <= 7) axis += `<span style="--w:${col}">${MON[d.getMonth()]}</span>`;
        lastMonth = d.getMonth();
      }
    }
    grid.innerHTML = html;
    $('#act-axis').innerHTML = axis;

    /* 连续天数 */
    let cur = 0, best = 0, run = 0;
    days.forEach(([, n]) => { run = n ? run + 1 : 0; best = Math.max(best, run); });
    for (let i = days.length - 1; i >= 0; i--) {
      if (days[i][1]) cur++;
      else if (i === days.length - 1) continue;                 // 今天还没读，不打断连续
      else break;
    }
    $('#act-stats').innerHTML =
      `<span><b>${total}</b>次阅读</span><span><b>${active}</b>天活跃</span><span><b>${cur}</b>天连续</span><span><b>${best}</b>天最长</span>`;
    $('#act-note').textContent = total
      ? '读一页停留约 15 秒即记一次，只保存在本机浏览器'
      : '阅读章节约 15 秒后自动记录，仅保存在本机浏览器。';

    grid.addEventListener('mouseover', e => {
      const c = e.target.closest('.c[data-d]');
      if (!c) return hideTip();
      const n = +c.dataset.n;
      showTip(c, `<b>${n ? n + ' 次阅读' : '没有阅读'}</b><br>${c.dataset.d} ${WD[+c.dataset.w]}`);
    });
    grid.addEventListener('mouseleave', hideTip);
    const sc = $('#act-scroll'); sc.scrollLeft = sc.scrollWidth;   // 窄屏默认看到最近
  }

  /* ───────── 知识拓扑 ───────── */
  function topology() {
    const map = $('#topo-map'), svg = $('#topo-edges');
    if (!map || !svg) return;
    const deps = JSON.parse(map.dataset.deps);                    // { part: [先修 part…] }
    const down = {};                                              // part -> 直接后续
    Object.entries(deps).forEach(([to, fr]) => fr.forEach(f => (down[f] = down[f] || []).push(+to)));
    const closure = (start, g) => {
      const seen = new Set(), st = [...(g[start] || [])];
      while (st.length) { const n = st.pop(); if (!seen.has(n)) { seen.add(n); (g[n] || []).forEach(x => st.push(x)); } }
      return seen;
    };
    const rowOf = no => $$('.topo-row').findIndex(r => r.querySelector(`#tp-${no}`));
    const NS = 'http://www.w3.org/2000/svg';
    let paths = [];

    function draw() {
      svg.innerHTML = ''; paths = [];
      if (matchMedia('(max-width: 820px)').matches) { svg.style.display = 'none'; return; }
      svg.style.display = '';
      const mr = map.getBoundingClientRect();
      svg.setAttribute('viewBox', `0 0 ${mr.width} ${mr.height}`);
      const box = no => {
        const r = $(`#tp-${no}`).getBoundingClientRect();
        return { x: r.left - mr.left, y: r.top - mr.top, w: r.width, h: r.height };
      };
      svg.innerHTML = '<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z" fill="currentColor"/></marker></defs>';
      /* 先把每张卡片上下沿的连接点分摊开，避免多条线挤在同一点 */
      const outs = {}, ins = {};
      Object.entries(deps).forEach(([to, fr]) => fr.forEach(f => {
        (outs[f] = outs[f] || []).push(+to); (ins[to] = ins[to] || []).push(f);
      }));
      const slot = (list, id) => (list.indexOf(id) + 1) / (list.length + 1);
      Object.entries(deps).forEach(([to, fr]) => fr.forEach(f => {
        to = +to;
        const a = box(f), b = box(to), ra = rowOf(f), rb = rowOf(to);
        const sx = a.x + a.w * slot(outs[f].slice().sort((p, q) => box(p).x - box(q).x), to);
        const ex = b.x + b.w * slot(ins[to].slice().sort((p, q) => box(p).x - box(q).x), f);
        let d;
        if (ra === rb) {                                           // 同一行：从侧边直连
          const left = a.x < b.x;
          const y = a.y + a.h / 2;
          d = `M${left ? a.x + a.w : a.x},${y} L${left ? b.x : b.x + b.w},${b.y + b.h / 2}`;
        } else {
          const sy = a.y + a.h, ey = b.y, k = Math.max(26, (ey - sy) / 2);
          d = `M${sx},${sy} C${sx},${sy + k} ${ex},${ey - k} ${ex},${ey - 1}`;
        }
        const p = document.createElementNS(NS, 'path');
        p.setAttribute('d', d); p.setAttribute('marker-end', 'url(#ar)');
        svg.appendChild(p); paths.push({ el: p, f, to });
      }));
      svg.setAttribute('width', mr.width); svg.setAttribute('height', mr.height);
    }

    function focus(no) {
      const pre = closure(no, deps), post = closure(no, down);
      map.classList.add('hl');
      $$('.part', map).forEach(p => {
        const n = +p.dataset.no;
        p.classList.toggle('self', n === no);
        p.classList.toggle('pre', pre.has(n));
        p.classList.toggle('post', post.has(n));
      });
      paths.forEach(({ el, f, to }) => {
        el.classList.toggle('pre', (pre.has(f) || f === no) && (pre.has(to) || to === no));
        el.classList.toggle('post', (post.has(to) || to === no) && (post.has(f) || f === no));
      });
    }
    function clear() {
      map.classList.remove('hl');
      $$('.part.self,.part.pre,.part.post', map).forEach(p => p.classList.remove('self', 'pre', 'post'));
      paths.forEach(({ el }) => el.classList.remove('pre', 'post'));
    }

    $$('.part', map).forEach(p => {
      p.addEventListener('mouseenter', () => focus(+p.dataset.no));
      p.addEventListener('mouseleave', clear);
      p.addEventListener('focusin', () => focus(+p.dataset.no));
      p.addEventListener('focusout', clear);
    });
    map.addEventListener('mouseover', e => {
      const c = e.target.closest('.ch');
      if (!c) return hideTip();
      showTip(c, `<b>${c.dataset.t}</b><br>${c.dataset.m}`);
    });
    map.addEventListener('mouseleave', hideTip);

    let t = 0;
    const redraw = () => { clearTimeout(t); t = setTimeout(draw, 80); };
    addEventListener('resize', redraw);
    if (document.fonts?.ready) document.fonts.ready.then(draw);
    if (window.ResizeObserver) new ResizeObserver(redraw).observe(map);
    draw();
  }

  const filter = $('#entry-filter');
  filter.hidden = false;
  filter.addEventListener('click', e => {
    const button = e.target.closest('button');
    if (!button) return;
    $$('button', filter).forEach(b => b.setAttribute('aria-pressed', b === button));
    $$('.entry').forEach(a => {
      a.hidden = button.textContent !== '全部' && a.dataset.kind !== button.textContent;
    });
  });
  heatmap();
  topology();
})();
