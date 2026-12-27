// 普通页和翻页阅读器共用。独立查看时只复制内容，原文中的交互状态保持不变。
(() => {
  'use strict';
  const icons = {
    expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
    copy: 'M8 8h12v13H8zM4 16H3V3h12v1',
    wrap: 'M3 5h17M3 11h14a4 4 0 0 1 0 8h-5m3-3-3 3 3 3M3 18h4',
    close: 'm6 6 12 12M6 18 18 6',
    minus: 'M5 12h14', plus: 'M5 12h14M12 5v14'
  };
  function button(icon, label, text = '') {
    const el = document.createElement('button');
    el.type = 'button';
    el.title = label;
    el.setAttribute('aria-label', label);
    if (icon) el.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="' + icons[icon] + '"/></svg>';
    if (text) el.append(text);
    return el;
  }
  function copyButton(content, label = '复制代码') {
    const el = button('copy', label);
    const status = document.createElement('span');
    status.setAttribute('role', 'status');
    status.textContent = '复制';
    el.className = 'copy';
    el.append(status);
    let timer;
    el.onclick = async () => {
      clearTimeout(timer);
      try {
        await navigator.clipboard.writeText(content.textContent);
        status.textContent = '已复制';
      } catch {
        if (content.closest('details')) content.closest('details').open = true;
        const range = document.createRange();
        range.selectNodeContents(content);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = '手动复制';
      }
      timer = setTimeout(() => { status.textContent = '复制'; }, 2000);
    };
    return el;
  }
  function opener(kind, source, title, text) {
    const el = button('expand', '放大查看' + title, text);
    el.className = 'media-open';
    el.setAttribute('aria-haspopup','dialog');
    el.onclick = () => view(kind,source,title);
    return el;
  }

  // 宽表格、长公式在自身区域内滑动。只在超出行宽时保留常驻展开入口。
  function measure(strip) {
    const frame = strip.parentElement;
    const wide = strip.scrollWidth > frame.clientWidth + 1;
    frame.classList.toggle('is-wide',wide);
    strip.tabIndex = wide ? 0 : -1;
    edges(strip);
  }
  function edges(strip) {
    strip.classList.toggle('more-left', strip.scrollLeft > 1);
    strip.classList.toggle('more-right', strip.scrollLeft + strip.clientWidth < strip.scrollWidth - 1);
  }
  const observer = new ResizeObserver(entries => {
    for (const {target} of entries) {
      const strip = target.closest('.media-strip');
      if (strip?.isConnected) measure(strip);
    }
  });
  function scrollFrame(frame) {
    if (frame.classList.contains('media-frame')) return;
    const table = frame.matches('.table-wrap');
    const source = frame.querySelector(table ? 'table' : '.katex-display');
    if (!source) return;
    const title = table ? '表格' : '公式';
    const strip = document.createElement(table ? 'div' : 'span');
    strip.className = 'media-strip';
    strip.setAttribute('role', 'group');
    strip.setAttribute('aria-label', title);
    frame.classList.add('media-frame');
    // KaTeX 自动渲染时会额外包一层 span。让滚动容器和展开按钮始终同级。
    strip.append(source);
    frame.replaceChildren(strip, opener(table ? 'table' : 'math', source,title));
    if (table) {
      for (const td of source.querySelectorAll('td')) {
        if (!td.querySelector('.katex') && td.textContent.trim().length > 10) td.classList.add('cell-prose');
      }
    }
    strip.addEventListener('scroll', () => edges(strip), {passive:true});
    observer.observe(strip);
    observer.observe(source);
  }
  function enhanceCode(root) {
    for (const box of root.querySelectorAll('.prose .codehilite')) {
      const pre = box.querySelector('pre');
      if (!pre || box.querySelector('.code-tools')) continue;
      const lang = box.dataset.lang || 'text';
      const tools = document.createElement('div');
      tools.className = 'code-tools';
      const label = document.createElement('span');
      label.textContent = lang === 'output' ? '输出' : lang;
      const wrap = button('wrap','自动换行');
      wrap.className = 'code-wrap';
      const setWrap = on => {
        box.classList.toggle('wrap-code',on);
        wrap.setAttribute('aria-pressed',String(on));
      };
      setWrap(matchMedia('(max-width: 680px)').matches && !['text','output','diff'].includes(lang));
      wrap.onclick = () => setWrap(!box.classList.contains('wrap-code'));
      pre.tabIndex = 0;
      tools.append(label, wrap, opener('code',pre,lang === 'output' ? '输出' : '代码'), copyButton(pre));
      box.prepend(tools);
    }
  }
  function enhanceFigures(root) {
    for (const fig of root.querySelectorAll('.prose .fig:not([data-rwidget]), .rs-hero.fig')) {
      const caption = fig.querySelector('figcaption');
      if (!caption || fig.querySelector('.figure-expand') || !fig.querySelector('svg')) continue;
      const open = opener('figure',fig,caption.querySelector('b')?.textContent || '插图','放大');
      open.classList.add('figure-expand');
      caption.prepend(open);
    }
    for (const frame of root.querySelectorAll('.prose .table-wrap, .prose .math-display')) scrollFrame(frame);
  }

  function view(kind,source,title) {
    const dialog = document.createElement('dialog');
    dialog.className = 'figure-view';
    dialog.dataset.kind = kind;
    dialog.setAttribute('aria-label',title);
    dialog.innerHTML = '<header><strong></strong></header><div class="media-viewport" tabindex="0"><div class="media-sheet"></div></div>';
    const header = dialog.querySelector('header');
    const viewport = dialog.querySelector('.media-viewport');
    const sheet = dialog.querySelector('.media-sheet');
    const figure = kind === 'figure';
    const original = figure ? source.querySelector('svg') : source;
    if (!original) return;
    const copy = original.cloneNode(true);
    if (kind === 'table') {
      // 表内的原文链接需要在弹窗关闭后定位。
      copy.addEventListener('click', e => { if (e.target.closest('a')) dialog.close(); });
    }
    copy.querySelectorAll('[tabindex]').forEach(el => el.removeAttribute('tabindex'));
    copy.removeAttribute('tabindex');
    if (figure) {
      sheet.classList.add('fig');
      const caption = source.querySelector('figcaption').cloneNode(true);
      caption.querySelector('button')?.remove();
      const footer = document.createElement('footer');
      footer.textContent = caption.textContent;
      dialog.append(footer);
    } else if (kind === 'math') {
      const tex = copy.querySelector('annotation[encoding="application/x-tex"]');
      if (tex) {
        const raw = document.createElement('code');
        raw.textContent = tex.textContent.trim();
        const tools = document.createElement('footer');
        tools.className = 'math-source';
        const details = document.createElement('details');
        details.innerHTML = '<summary>LaTeX</summary>';
        details.append(raw);
        tools.append(details, copyButton(raw,'复制 LaTeX'));
        dialog.append(tools);
      }
    } else if (kind === 'code') {
      sheet.classList.add('codehilite');
      header.append(copyButton(copy));
    }
    sheet.append(copy);
    header.querySelector('strong').textContent = title;
    const minus = button('minus','缩小');
    const reset = button(null,'重置缩放');
    reset.className = 'reset-zoom';
    const plus = button('plus','放大');
    const close = button('close','关闭');
    close.autofocus = true;
    header.append(minus,reset,plus,close);
    const levels = [.6,.8,1,1.25,1.5,2,2.5,3,4];
    let index = 2;
    function zoom(i) {
      const x = (viewport.scrollLeft + viewport.clientWidth / 2) / viewport.scrollWidth;
      const y = (viewport.scrollTop + viewport.clientHeight / 2) / viewport.scrollHeight;
      index = Math.max(0,Math.min(levels.length-1,i));
      const scale = levels[index];
      sheet.style.setProperty('--zoom',scale);
      reset.textContent = Math.round(scale * 100) + '%';
      minus.disabled = !index;
      plus.disabled = index === levels.length - 1;
      viewport.scrollLeft = index === 2 ? 0 : x * viewport.scrollWidth - viewport.clientWidth / 2;
      viewport.scrollTop = index === 2 ? 0 : y * viewport.scrollHeight - viewport.clientHeight / 2;
    }
    minus.onclick = () => zoom(index-1);
    plus.onclick = () => zoom(index+1);
    reset.onclick = () => zoom(2);
    close.onclick = () => dialog.close();
    dialog.addEventListener('keydown', e => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (['+','=','-','0'].includes(e.key)) {
        e.preventDefault();
        zoom(e.key === '0' ? 2 : index + (e.key === '-' ? -1 : 1));
      }
    });
    dialog.addEventListener('click', e => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) dialog.close();
    });
    dialog.addEventListener('close', () => dialog.remove(), {once:true});
    (document.fullscreenElement || document.body).append(dialog);
    dialog.showModal();
    zoom(2);
    if (kind === 'math' && sheet.scrollWidth > viewport.clientWidth) {
      // 优先展示全式；过长的矩阵仍能平移，不把正文压成极小的字。
      const ratio = viewport.clientWidth / sheet.scrollWidth;
      zoom(ratio >= .82 ? 1 : 0);
      viewport.scrollLeft = 0;
    }
  }
  document.addEventListener('click', e => {
    const svg = e.target.closest('.prose .fig:not(.widget) > svg, .rs-hero.fig > svg');
    if (svg && !e.target.closest('a')) svg.parentElement.querySelector('.figure-expand')?.click();
    const formula = e.target.closest('.math-display .media-strip');
    if (formula && !e.target.closest('a') && !window.getSelection()?.toString()) {
      formula.parentElement.querySelector('.media-open').click();
    }
  });
  window.xhdCopy = enhanceCode;
  window.xhdFigures = enhanceFigures;
  enhanceCode(document);
  enhanceFigures(document);
})();
