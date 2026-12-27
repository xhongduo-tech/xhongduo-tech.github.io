/* PDF 导出页：把要导出的章节从各页面取回、拼成一份连续的文档，交给浏览器打印成 PDF。
 *   ?s=1-1/s1   一个小节          ?c=1-1   一章（章首页 + 全部小节）
 *   ?all=1      全书              &w=1     只含已写成正文的小节
 *   &auto=1     准备好后自动弹出打印对话框 */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const BASE = document.body.dataset.base || '';
  const P = new URLSearchParams(location.search);
  const KATEX = `${BASE}/static/vendor/katex/`;
  const MATH_OPTS = { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }], throwOnError: false, trust: true, strict: false };
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const status = t => { $('#pdf-status').textContent = t; };
  document.documentElement.dataset.theme = 'light';

  const loadScript = src => new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = rej; document.head.append(s); });
  async function ensureKatex() {
    if (!$('link[href*="katex"]')) document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: KATEX + 'katex.min.css' }));
    if (!window.katex) { await loadScript(KATEX + 'katex.min.js'); }
    if (!window.renderMathInElement) { await loadScript(KATEX + 'contrib/auto-render.min.js'); }
  }

  async function main() {
    const M = await fetch(`${BASE}/reader.json`).then(r => r.json());
    const only = P.get('w') === '1';
    const written = $('#pdf-w');
    if (written) written.checked = only;

    // 范围下拉
    const sel = $('#pdf-scope');
    const cur = P.get('s') ? `s=${P.get('s')}` : P.get('c') ? `c=${P.get('c')}` : P.get('v') ? `v=${P.get('v')}` : 'all=1';
    const opts = [['all=1', '全书']];
    for (const v of M.volumes) opts.push([`v=${v.id}`, `${v.label} · ${v.title}`]);
    for (const p of M.parts) for (const ch of p.ch) opts.push([`c=${ch.s}`, `${ch.id} ${ch.t}`]);
    const known = new Set(opts.map(o => o[0]));
    if (!known.has(cur)) { const u = M.units.find(u => u.u === `/book/${P.get('s')}/`); opts.push([cur, u ? u.t : cur]); }
    sel.replaceChildren(...opts.map(([v,t]) => new Option(t,v,v===cur,v===cur)));
    const go = () => { const q = new URLSearchParams(sel.value); if (written?.checked) q.set('w', '1'); location.search = q.toString(); };
    if (P.get('choose') === '1') {
      // 让 iOS 的原生选择器先完成选择。滚动选项时不跳页，也不取回整卷。
      $('#pdf-doc').hidden = true;
      const print = $('#pdf-go'), save = $('#pdf-save');
      const prompt = new Option('选择卷或章', '', true, true);
      prompt.disabled = true;
      sel.prepend(prompt);
      sel.selectedIndex = 0;
      print.textContent = '开始排版';
      const files = await fetch(BASE + '/editions.json').then(r => r.ok ? r.json() : {}).catch(() => ({}));
      function preview() {
        const q = new URLSearchParams(sel.value), v = q.get('v');
        const file = v ? `llm-book-vol-${v}.pdf` : 'llm-book.pdf';
        const direct = !written?.checked && (v || q.has('all')) && files[file] > 0;
        save.hidden = !direct;
        print.hidden = !!direct;
        print.disabled = !sel.value;
        if (direct) {
          save.href = BASE + '/' + file;
          save.download = v ? 'LLM-全书-卷'+v+'.pdf' : 'LLM-全书.pdf';
          save.textContent = '下载 PDF · ' + (files[file] / 1e6).toFixed(1) + ' MB';
          status('已按章节添加书签，可下载后离线阅读。');
        } else if (!sel.value) {
          status('请选择需要的范围。');
        } else {
          status(q.has('c') ? '将在本机排版所选章节。' : '本机排版需要较多内存，手机建议分章导出。');
        }
      }
      print.addEventListener('click', go);
      sel.addEventListener('change', preview);
      written?.addEventListener('change', preview);
      preview();
      return;
    }
    sel.addEventListener('change', go);
    written?.addEventListener('change', go);

    // 选出单元
    let units;
    if (P.get('s')) units = M.units.filter(u => u.u === `/book/${P.get('s')}/`);
    else if (P.get('c')) units = M.units.filter(u => u.c === P.get('c'));
    else if (P.get('v')) units = M.units.filter(u => String(u.v) === P.get('v'));
    else units = M.units.slice();
    if (only) {
      const keep = new Set(M.units.filter(u => u.k === 's' && u.w).map(u => u.c));
      units = units.filter(u => (u.k === 's' ? u.w : keep.has(u.c)));
    }
    if (!units.length) { status('没有可导出的内容。'); return; }
    const isAll = !P.get('s') && !P.get('c');
    $('#pdf-cover').hidden = !isAll;
    $('#pdf-toc').hidden = !isAll;
    const volume = M.volumes.find(v => String(v.id) === P.get('v'));
    if (volume) $('.pc-sub').textContent = volume.label + ' · ' + volume.title;
    if (isAll && (only || volume)) { // 目录里去掉没有正文的章
      const keep = new Set(units.map(u => u.c));
      const partial = units.some(u => u.k === 's' && !u.w);
      $('.pc-meta').textContent = `${keep.size} 章 · ${units.length - keep.size} 节${partial ? '（含大纲）' : ''}`;
      $$('#pdf-toc li').forEach(li => { if (!keep.has(li.firstElementChild.getAttribute('href').slice(3))) li.remove(); });
      $$('#pdf-toc .pt-part').forEach(d => { if (!$('li', d)) d.remove(); });
    }

    // 并发取回
    const out = new Array(units.length); let done = 0, next = 0;
    const worker = async () => {
      while (next < units.length) {
        const i = next++, u = units[i];
        for (let t = 0; t < 3; t++) {
          try {
            const html = await fetch(BASE + u.u).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); });
            const doc = new DOMParser().parseFromString(html, 'text/html');
            out[i] = { u, art: doc.querySelector('article.page'), math: !!doc.querySelector('link[href*="katex"]') };
            break;
          } catch { await sleep(300 * (t + 1)); }
        }
        status(`正在取回页面 ${++done} / ${units.length} …`);
      }
    };
    await Promise.all(Array.from({ length: 8 }, worker));

    // 拼文档
    const inc = new Map(units.map(u => [u.u, 'u-' + u.u.replace(/^\/book\/|\/$/g, '').replace(/\//g, '-')]));
    const host = $('#pdf-units'); let math = false;
    out.forEach((o, i) => {
      if (!o || !o.art) return;
      const id = inc.get(o.u.u), pre = id + '-';
      const sec = document.createElement('section');
      sec.className = `pdf-unit k-${o.u.k}${o.u.w ? ' w-1' : ''}`; sec.id = id;
      const art = document.adoptNode(o.art);
      $$('.crumbrow, .crumbs, .folio, .rd-tools, .endcheck, .sec-points, .replay', art).forEach(e => e.remove());
      $$('[id]', art).forEach(e => { if (!e.closest('svg')) e.id = pre + e.id; });
      $$('a[href]', art).forEach(a => {
        const h = a.getAttribute('href');
        if (h.startsWith('#')) { a.setAttribute('href', '#' + pre + h.slice(1)); return; }
        try {
          const url = new URL(a.href, location.href);
          let p = url.pathname; if (BASE && p.startsWith(BASE)) p = p.slice(BASE.length); if (!p.endsWith('/')) p += '/';
          if (url.origin !== location.origin) return;
          const tid = inc.get(p);
          if (tid) a.setAttribute('href', '#' + (url.hash ? tid + '-' + url.hash.slice(1) : tid));
          else if ($('#pdf-doc').dataset.origin) a.href = new URL(url.pathname + url.search + url.hash, $('#pdf-doc').dataset.origin);
        } catch { /* ignore */ }
      });
      $$('details', art).forEach(d => { d.open = true; });
      sec.append(art); host.append(sec);
      math ||= o.math;
    });

    // 保留控件的当前读数和图形，打印时也能独立读懂算例。
    window.xhdMountWidgets?.(host);
    let fallback = false;
    status('排版公式…');
    if (math) { try { await ensureKatex(); window.renderMathInElement($('#pdf-doc'), MATH_OPTS); } catch { fallback = true; } }
    if (document.fonts?.ready) await document.fonts.ready;
    await sleep(200);

    const words = $('#pdf-doc').innerText.length;
    if (host.children.length !== units.length) {
      status('部分页面加载失败，请刷新后重新导出。');
      return;
    }
    status(`已准备好 ${units.length} 个页面，约 ${(words / 1000).toFixed(0)} 千字。` +
      (fallback ? '公式排版未完成。请刷新后重试，或下载全书 PDF。' : '可以打印或另存为 PDF。'));
    $('#pdf-go').disabled = false;
    $('#pdf-go').addEventListener('click', () => window.print());
    document.body.dataset.pdfReady = '1'; window.__pdfReady = true;
    if (P.get('auto') === '1') setTimeout(() => window.print(), 400);
  }
  main().catch(e => { console.error(e); status('出错了：' + e.message); });
})();
