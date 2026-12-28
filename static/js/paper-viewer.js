// Keep both panes mounted, including their scroll offsets and unsaved input.
const compact = matchMedia('(max-width:900px), (max-width:1100px) and (max-height:540px) and (pointer:coarse)');
const desk = document.getElementById('main');
const views = document.querySelectorAll('.paper-views button');
function layout(mode) {
  desk.dataset.view = mode;
  for (const b of views) b.setAttribute('aria-pressed', String(b.dataset.pane === mode));
}
for (const b of views) b.onclick = () => layout(b.dataset.pane);
layout('both');
// WebKit limits History API writes. Coalesce rapid paging without delaying
// navigation itself or overwriting an unrelated back/forward navigation.
// A short burst of normal page turns must reach history before the reader
// leaves. Collapse same-task updates, then pace only sustained rapid paging.
let credits = 8, lastRefill = performance.now(), writeTimer, writeId = 0;
export function rememberURL(url) {
  clearTimeout(writeTimer);
  const id = ++writeId;
  const original = location.href;
  if (new URL(url,original).href === original) return;
  function write() {
    if (id !== writeId || location.href !== original) return;
    const now = performance.now();
    credits = Math.min(8, credits + (now - lastRefill) / 360);
    lastRefill = now;
    if (credits < 1) {
      writeTimer = setTimeout(write, Math.ceil((1 - credits) * 360));
      return;
    }
    credits--;
    try { history.replaceState(null,'',url); }
    catch (error) { if (error.name !== 'SecurityError') throw error; }
  }
  queueMicrotask(write);
}

// Rotation reflows every earlier note. Keep the paragraph at the top in place
// instead of restoring a pixel offset that now belongs to a different note.
const reading = desk.querySelector('.annotation-scroll');
let readingWidth = reading.clientWidth, passage, offset;
function recordPassage() {
  if (readingWidth !== reading.clientWidth || desk.dataset.editing) return;
  const r = reading.getBoundingClientRect();
  const hit = document.elementFromPoint(r.left + r.width/2,r.top + 24);
  if (!reading.contains(hit)) return;
  passage = hit.closest('p,h2,h3,pre,.worked,.annotation,section,.foreword');
  if (passage && reading.contains(passage)) offset = passage.getBoundingClientRect().top-r.top;
  else passage = null;
}
reading.addEventListener('scroll',recordPassage,{passive:true});
// A note link can arrive between reflow and ResizeObserver. The reader chose a
// new passage, so discard the pre-rotation position before scrolling to it.
export function alignNote(note) {
  passage = null;
  readingWidth = reading.clientWidth;
  reading.scrollTop += note.getBoundingClientRect().top - reading.getBoundingClientRect().top - 10;
}
new ResizeObserver(() => {
  if (readingWidth !== reading.clientWidth && !desk.dataset.editing && passage?.offsetHeight) {
    reading.scrollTop += passage.getBoundingClientRect().top - reading.getBoundingClientRect().top - offset;
  }
  readingWidth = reading.clientWidth;
  recordPassage();
}).observe(reading);
export function revealPane(mode, target) {
  if (compact.matches && desk.dataset.view !== 'both' && desk.dataset.view !== mode) {
    layout(mode);
    target?.focus({preventScroll:true});
  }
}

// iOS shrinks the visual viewport while keeping the layout viewport at full
// height. Ignore pinch zoom and ordinary toolbar movement.
const visual = window.visualViewport;
if (visual) {
  for (const button of desk.querySelectorAll('[data-blur]')) {
    button.onclick = () => document.getElementById(button.dataset.blur).blur();
  }
  let pending;
  function fitInput() {
    pending = 0;
    const field = document.activeElement;
    if (!compact.matches || visual.scale > 1.05 || innerHeight - visual.height < 100 ||
        !field?.matches('#memo-body,#find-query,#page-memo')) {
      delete desk.dataset.editing;
      return;
    }
    desk.dataset.editing = field.id;
    desk.style.setProperty('--input-top', visual.offsetTop+'px');
    desk.style.setProperty('--input-height', visual.height+'px');
    if (field.id === 'page-memo') {
      const pane = field.closest('.annotation-scroll');
      pane.scrollTop += field.getBoundingClientRect().top - pane.getBoundingClientRect().top - 8;
    }
  }
  const schedule = () => { pending ||= requestAnimationFrame(fitInput); };
  visual.addEventListener('resize',schedule);
  visual.addEventListener('scroll',schedule);
  desk.addEventListener('focusin',schedule);
  desk.addEventListener('focusout',schedule);
}

// One rendering and version-checking path for annotated and independent reading.
export function createViewer({onBrowse, onPage, markPage, focusArea}) {
  const $ = id => document.getElementById(id);
  const viewer = $('viewer'), sheet = $('sheet'), status = $('paper-status');
  const doc = $('main').dataset.doc, count = Number($('main').dataset.pages);
  const url = $('pdf-link').href;
  let pdf, TextLayer, task, textTask, displayed, revision = 0, loadId = 0, page = 1;
  let deferred = false;
  function clearPage() {
    textTask?.cancel();
    textTask = null;
    // PDF.js retains each visited page's decoded images and operator list.
    // Keep only the displayed page warm for zoom and rotation.
    if (displayed && (!pdf || displayed.pageNumber !== page)) {
      displayed.cleanup();
      displayed = null;
    }
    const canvas = sheet.querySelector('canvas');
    if (canvas) canvas.width = canvas.height = 0;
    sheet.replaceChildren();
    delete sheet.dataset.stamp;
  }
  function message(s) {
    status.textContent = s;
    status.hidden = !s;
  }
  function center(width = viewer.clientWidth, height = viewer.clientHeight) {
    if (!sheet.dataset.stamp?.startsWith(loadId+'/'+page+'/') || !sheet.clientHeight) return;
    return [width >= sheet.clientWidth ? .5 : (viewer.scrollLeft+width/2)/sheet.clientWidth,
            height >= sheet.clientHeight ? .5 : (viewer.scrollTop+height/2)/sheet.clientHeight];
  }
  async function render(anchor) {
    if (!pdf) return;
    // Safari 在后台可能暂停 PDF.js 所用的动画帧。只保留最后一次翻页请求。
    if (document.hidden) { deferred = true; return; }
    let zoom = Number($('zoom').value);
    if ($('zoom').value === 'area') {
      const note = desk.querySelector('.annotation[aria-current=true]');
      const w = Number(note?.dataset.box?.split(',')[2]);
      // 居中时两边各留出一个页边角标，窄屏下也能点回中文解读。
      const gutter = Math.max(26, (note?.dataset.id?.length || 0) * 7 + 6) + 5;
      const available = 100 * (1 - 2 * gutter / Math.max(1, viewer.clientWidth));
      zoom = w && Number(note.dataset.page) === page ? Math.min(4, Math.max(1, available / w)) : 1;
    }
    const width = Math.floor(viewer.clientWidth * zoom);
    if (!width) { deferred = true; return; }
    deferred = false;
    const id = ++revision;
    task?.cancel();
    const stamp = [loadId,page,width].join('/');
    if (sheet.dataset.stamp === stamp) { task = null; markPage(); if (!anchor) focusArea(); return; }
    // Keep the current page visible during a resize. Never retain another page's pins.
    if (!sheet.dataset.stamp?.startsWith(loadId+'/'+page+'/')) {
      clearPage();
    }
    let canvas, pg;
    try {
      pg = await pdf.getPage(page);
      if (id !== revision) return;
      const scale = width/pg.getViewport({scale:1}).width;
      const viewport = pg.getViewport({scale});
      // Match a Retina display at normal zoom, but cap the backing store for
      // high zoom and immediately release discarded canvases on page changes.
      const ratio = Math.min(Math.max(1.5,devicePixelRatio),3,4096/Math.max(width,viewport.height),
                             Math.sqrt(12000000/(width*viewport.height)));
      canvas = document.createElement('canvas');
      canvas.width = Math.ceil(width*ratio);
      canvas.height = Math.ceil(viewport.height*ratio);
      canvas.style.height = viewport.height+'px';
      canvas.setAttribute('aria-label','原文第 '+page+' 页');
      let context = canvas.getContext('2d',{alpha:false});
      if (!context) {
        canvas.width = Math.ceil(canvas.width/2);
        canvas.height = Math.ceil(canvas.height/2);
        context = canvas.getContext('2d',{alpha:false});
      }
      if (!context) throw Error('canvas');
      task = pg.render({canvasContext:context, viewport,
                        transform:[canvas.width/width,0,0,canvas.height/viewport.height,0,0]});
      await task.promise;
      if (id !== revision) return;
      task = null;
      message('');
      clearPage();
      displayed = pg;
      sheet.style.width = width+'px';
      sheet.dataset.stamp = stamp;
      const layer = document.createElement('div');
      layer.className = 'original-text';
      layer.style.setProperty('--total-scale-factor',scale);
      sheet.replaceChildren(canvas,layer);
      markPage();
      if (anchor) viewer.scrollTo(anchor[0]*sheet.clientWidth-viewer.clientWidth/2,
                                  anchor[1]*sheet.clientHeight-viewer.clientHeight/2);
      else focusArea();
      // Keep the canvas and annotations usable even on scanned or malformed pages.
      try {
        const initialY = viewer.scrollTop;
        textTask = new TextLayer({textContentSource:pg.streamTextContent(),container:layer,viewport});
        await textTask.render();
        if (id === revision) {
          textTask = null;
          markPage();
          if (!anchor && $('zoom').value === 'area' && viewer.scrollTop === initialY) focusArea();
        }
      } catch { layer.remove(); }
    } catch (e) {
      if (id === revision) {
        task = null;
        message('本页显示失败，请点「原文」对照本页。');
      }
    } finally {
      if (canvas && !canvas.isConnected) canvas.width = canvas.height = 0;
      if (pg && pg !== displayed && pg.pageNumber !== page) pg.cleanup();
    }
  }
  function resume() {
    if (!pdf || document.hidden || !deferred) return;
    const samePage = sheet.dataset.stamp?.startsWith(loadId+'/'+page+'/');
    render(samePage && $('zoom').value !== 'area' ? center() : undefined);
  }
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) return resume();
    if (task) {
      ++revision;
      task.cancel();
      task = null;
      deferred = true;
    }
  });
  window.addEventListener('pageshow', resume);
  function turn(p) {
    page = Math.max(1,Math.min(count,Math.round(Number(p)) || page));
    $('page-num').value = page;
    $('page-back').disabled = page===1;
    $('page-next').disabled = page===count;
    $('pdf-link').href = url+'#page='+page;
    onPage(page);
    render();
  }
  $('page-back').onclick = () => onBrowse(page-1);
  $('page-next').onclick = () => onBrowse(page+1);
  $('page-num').onchange = e => onBrowse(e.target.value);
  $('page-num').onkeydown = e => { if (e.key==='Enter' && !e.isComposing && e.keyCode!==229) e.target.blur(); };
  $('zoom').onchange = () => render($('zoom').value === 'area' ? undefined : center());
  let viewerWidth = 0, viewerHeight = 0;
  new ResizeObserver(() => {
    const width = viewer.clientWidth, height = viewer.clientHeight;
    if (width !== viewerWidth) {
      render($('zoom').value === 'area' ? undefined : center(viewerWidth,viewerHeight));
    } else if (height < viewerHeight && viewerHeight-height > 90 && sheet.dataset.stamp) {
      // Returning from the full page to a split view can hide the active mark.
      const mark = sheet.querySelector('.highlight[aria-current=true]');
      const offset = parseFloat(mark?.style.getPropertyValue('--badge-offset')) || 0;
      const y = mark && mark.offsetTop + offset - viewer.scrollTop;
      if (mark && y + 25 >= height && y < viewerHeight) focusArea();
    }
    viewerWidth = width;
    viewerHeight = height;
  }).observe(viewer);
  async function openPaper(file) {
    const id = ++loadId;
    ++revision;
    task?.cancel();
    const old = pdf;
    pdf = null;
    clearPage();
    message(file ? '正在打开本地文件…' : '正在读取论文原文…');
    const timer = setTimeout(() => {
      if (id===loadId) message('加载较慢，可点「原文」下载 '+doc+'，再用「本地 PDF」打开。');
    },12000);
    try {
      const root = new URL('../vendor/pdfjs/',import.meta.url);
      const lib = await import(new URL('pdf.min.mjs',root));
      TextLayer = lib.TextLayer;
      lib.GlobalWorkerOptions.workerSrc = new URL('pdf.worker.min.mjs',root).href;
      const input = file ? {data:await file.arrayBuffer()} : {url};
      // PMLR URLs have no version suffix. Verify the bytes before placing any marks.
      if (!file && new URL(url).hostname === 'proceedings.mlr.press') {
        const response = await fetch(url);
        if (!response.ok) throw Error('fetch');
        delete input.url;
        input.data = await response.arrayBuffer();
      }
      if (input.data && crypto.subtle) {
        const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256',input.data));
        const digest = [...bytes].map(n=>n.toString(16).padStart(2,'0')).join('');
        if (digest!==$('main').dataset.hash) throw Error('version');
      }
      const next = await lib.getDocument({...input, wasmUrl:new URL('wasm/',root).href,
        standardFontDataUrl:new URL('standard_fonts/',root).href, isEvalSupported:false,enableXfa:false}).promise;
      if (id!==loadId) { next.destroy(); return; }
      if (next.numPages!==count) { next.destroy(); throw Error('pages'); }
      pdf = next;
      message('正在排版原文…');
      render();
    } catch (error) {
      if (id!==loadId) return;
      console.warn('PDF',error);
      if (old) { pdf = old; render(); alert('打开失败，请核对原文版本 '+doc+'，应有 '+count+' 页。'); return; }
      message((['pages','version'].includes(error.message)?'原文与批注版本不符。':'无法读取原文。')+'请点「原文」下载 '+doc+'，用「本地 PDF」打开同一版本。文件仅在浏览器内读取。');
    } finally {
      clearTimeout(timer);
      if (old && pdf!==old) old.destroy();
    }
  }
  $('local').onclick = () => $('file').click();
  $('file').onchange = e => {
    const file = e.target.files[0];
    if (file) openPaper(file);
    e.target.value = '';
  };
  openPaper();
  return turn;
}
