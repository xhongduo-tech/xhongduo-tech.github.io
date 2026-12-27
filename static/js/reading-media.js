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
    if (strip.classList.contains('math-inline')) {
      // 短行内式不占 Tab 顺序。宽度或字号变化时才重新测量。
      if (strip.scrollWidth > strip.clientWidth + 1) strip.tabIndex = 0;
      else strip.removeAttribute('tabindex');
      return;
    }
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
  // WebKit 会在按钮改变网格列宽时再次通知。合并同一帧的表格和容器变更。
  const pending = new Set();
  const observer = new ResizeObserver(entries => {
    if (!pending.size) requestAnimationFrame(() => {
      for (const strip of pending) if (strip.isConnected) measure(strip);
      pending.clear();
    });
    for (const {target} of entries) {
      const strip = target.closest('.media-strip,.math-inline');
      if (strip) pending.add(strip);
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
    for (const inline of root.querySelectorAll('.prose .math-inline:not(table *)')) observer.observe(inline);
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
    let scale = 1, autoFit = kind === 'math';
    // 以内容为参照，居中图的上下留白不参与缩放。
    function anchor(x,y) {
      const box = sheet.getBoundingClientRect();
      return {u:(x-box.left)/box.width, v:(y-box.top)/box.height};
    }
    function zoom(value, point, x, y) {
      scale = Math.max(levels[0],Math.min(levels.at(-1),value));
      sheet.style.setProperty('--zoom',scale);
      reset.textContent = Math.round(scale * 100) + '%';
      minus.disabled = scale === levels[0];
      plus.disabled = scale === levels.at(-1);
      if (!point) return viewport.scrollTo(0,0);
      const box = sheet.getBoundingClientRect();
      viewport.scrollBy(box.left + point.u*box.width - x, box.top + point.v*box.height - y);
    }
    function step(direction) {
      autoFit = false;
      const box = viewport.getBoundingClientRect();
      const x = box.left + box.width/2, y = box.top + box.height/2;
      const next = direction > 0 ? levels.find(n => n > scale) : levels.filter(n => n < scale).pop();
      if (next) zoom(next,anchor(x,y),x,y);
    }
    minus.onclick = () => step(-1);
    plus.onclick = () => step(1);
    reset.onclick = () => { autoFit = false; zoom(1); };
    close.onclick = () => dialog.close();
    // 只拦截查看器中的双指缩放，单指移动、长按选字和正文页面缩放交给浏览器。
    let pinch, zoomFrame;
    function fingers(e) {
      const [a,b] = e.touches;
      const x = (a.clientX+b.clientX)/2, y = (a.clientY+b.clientY)/2;
      const distance = Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY));
      return {x,y,distance};
    }
    function paintPinch() {
      zoomFrame = 0;
      const {x,y,distance} = pinch.latest;
      zoom(distance*pinch.ratio,pinch.point,x,y);
    }
    function move(e) {
      if (e.touches.length !== 2) return;
      if (e.cancelable) e.preventDefault();
      pinch.latest = fingers(e);
      zoomFrame ||= requestAnimationFrame(paintPinch);
    }
    function endPinch(e) {
      if (!pinch) return;
      viewport.removeEventListener('touchmove',move);
      cancelAnimationFrame(zoomFrame);
      if (zoomFrame && e?.type === 'touchend') paintPinch();
      zoomFrame = 0;
      pinch = null;
    }
    viewport.addEventListener('touchstart',e => {
      if (e.touches.length !== 2) return endPinch();
      if (e.cancelable) e.preventDefault();
      const {x,y,distance} = fingers(e);
      autoFit = false;
      pinch = {point:anchor(x,y),ratio:scale/distance};
      viewport.addEventListener('touchmove',move,{passive:false});
    },{passive:false});
    viewport.addEventListener('touchend',endPinch);
    viewport.addEventListener('touchcancel',endPinch);
    if (figure || kind === 'math') {
      // iOS 连续轻点不一定发送 dblclick。排除长按、单指滑动和多指手势。
      let down, last;
      const toggle = e => {
        if (e.target.closest('a') || window.getSelection()?.toString()) return;
        autoFit = false;
        if (scale > 1) zoom(1);
        else zoom(2,anchor(e.clientX,e.clientY),e.clientX,e.clientY);
      };
      const near = (a,b) => Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY) < 20;
      viewport.onpointerdown = e => {
        down = e.isPrimary && e.pointerType === 'touch' ? e : null;
        if (!down) last = null;
      };
      viewport.onpointercancel = () => { down = last = null; };
      viewport.onpointerup = e => {
        if (!down || e.timeStamp-down.timeStamp > 280 || !near(down,e)) last = null;
        else if (last && e.timeStamp-last.timeStamp < 350 && near(last,e)) {
          last = null;
          toggle(e);
        } else last = e;
        down = null;
      };
      viewport.ondblclick = e => {
        e.preventDefault();
        if (matchMedia('(hover:hover)').matches) toggle(e);
      };
    }
    dialog.addEventListener('keydown', e => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (['+','=','-','0'].includes(e.key)) {
        e.preventDefault();
        if (e.key === '0') reset.click();
        else step(e.key === '-' ? -1 : 1);
      }
    });
    dialog.addEventListener('click', e => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) dialog.close();
    });
    (document.fullscreenElement || document.body).append(dialog);
    dialog.showModal();
    function fit() {
      zoom(1);
      if (autoFit && sheet.scrollWidth > viewport.clientWidth) {
        const padding = 2 * parseFloat(getComputedStyle(sheet).paddingLeft);
        const ratio = (viewport.clientWidth-padding) / (sheet.scrollWidth-padding);
        zoom(Math.floor(ratio*100)/100);
      }
    }
    fit();
    // 旋转时 Safari 可能先修正滚动距离，再派发 resize。保留旧尺寸下的内容中心。
    let width = viewport.clientWidth, height = viewport.clientHeight, center;
    function remember() {
      if (width !== viewport.clientWidth || height !== viewport.clientHeight) return;
      const box = viewport.getBoundingClientRect();
      center = anchor(box.left + width/2,box.top + height/2);
      if (!figure && !autoFit && viewport.scrollLeft <= 0) center.u = 0;
      if (kind === 'code' && viewport.scrollTop <= 0) center.v = 0;
    }
    remember();
    viewport.addEventListener('scroll',remember,{passive:true});
    const resize = new ResizeObserver(() => {
      if (!dialog.open || (width === viewport.clientWidth && height === viewport.clientHeight)) return;
      endPinch();
      width = viewport.clientWidth;
      height = viewport.clientHeight;
      if (autoFit) fit();
      else {
        const box = viewport.getBoundingClientRect();
        zoom(scale,center,box.left + width/2,box.top + height/2);
      }
      remember();
    });
    resize.observe(viewport);
    dialog.addEventListener('close', () => {
      resize.disconnect();
      endPinch();
      dialog.remove();
    }, {once:true});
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
