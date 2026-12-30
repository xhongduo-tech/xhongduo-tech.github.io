// Keep both panes mounted, including their scroll offsets and unsaved input.
const compact = matchMedia('(max-width:900px), (max-width:1100px) and (max-height:540px) and (pointer:coarse)');
const desk = document.getElementById('main');
const views = document.querySelectorAll('.paper-views button');
function layout(mode) {
  const previous = desk.dataset.view;
  desk.dataset.view = mode;
  if (previous && previous !== mode) desk.dispatchEvent(new Event('paperlayout'));
  for (const b of views) b.setAttribute('aria-pressed', String(b.dataset.pane === mode));
}
for (const b of views) b.onclick = () => layout(b.dataset.pane);
layout('both');

// The referrer omits fragments. Returning through history also restores the
// route, search, page number and scroll position of the originating shelf.
const catalog = new URL(document.body.dataset.base + '/article/', location.origin);
const frame = window.frameElement?.id === 'paper-frame' ? window.frameElement : null;
const from = new URL(frame?.dataset.from || document.referrer || location.href);
if (frame || (from.origin === catalog.origin && from.pathname === catalog.pathname && history.length > 1)) {
  const back = desk.querySelector('.desk-title > a');
  back.textContent = '‹ 返回';
  back.href = from.href;
  back.addEventListener('click', event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    (frame ? parent : window).history.back();
  });
}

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
    try {
      history.replaceState(null,'',url);
      if (frame?.isConnected) parent.history.replaceState(parent.history.state,'',location.href);
    }
    catch (error) { if (error.name !== 'SecurityError') throw error; }
  }
  queueMicrotask(write);
}

// Rotation reflows every earlier note. Keep the paragraph at the top in place
// instead of restoring a pixel offset that now belongs to a different note.
const readingLine = .36;
const reading = desk.querySelector('.annotation-scroll');
const panes = desk.querySelector('.panes');
const reducedMotion = matchMedia('(prefers-reduced-motion:reduce)');
// Ignore scroll events produced by navigation, layout and PDF-to-note alignment.
// A new gesture can interrupt a smooth alignment immediately.
let alignedTop = 0, aligning = false;
export function scrollNotes(top, smooth=false) {
  const target = Math.max(0,Math.min(top,reading.scrollHeight-reading.clientHeight));
  aligning = smooth && Math.abs(reading.scrollTop-target)>1;
  reading.scrollTo({top:target,behavior:aligning?'smooth':'instant'});
  alignedTop = aligning ? target : reading.scrollTop;
}
let readingWidth = reading.clientWidth, passage, offset;
function recordPassage() {
  if (readingWidth !== reading.clientWidth || desk.dataset.editing || panes.classList.contains('resizing')) return;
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
export function alignNote(note,following=false) {
  passage = null;
  readingWidth = reading.clientWidth;
  const rect = note.getBoundingClientRect();
  const top = rect.top - reading.getBoundingClientRect().top;
  // Keep both passages at a similar eye level. For a long explanation
  // leave the heading visible, and for a direct jump show it at the top.
  const height = reading.clientHeight;
  const inset = following ? Math.max(10, height * readingLine - rect.height/2) : 10;
  const distance = top - inset;
  if (following && top >= 0 && Math.abs(distance) < Math.min(60,height*.08)) return;
  scrollNotes(reading.scrollTop+distance,following && Math.abs(distance)<height && !reducedMotion.matches);
}
new ResizeObserver(() => {
  if (readingWidth !== reading.clientWidth && !desk.dataset.editing && passage?.offsetHeight) {
    scrollNotes(reading.scrollTop + passage.getBoundingClientRect().top - reading.getBoundingClientRect().top - offset);
  }
  readingWidth = reading.clientWidth;
  recordPassage();
}).observe(reading);
export function revealPane(mode, target) {
  if (desk.dataset.view !== 'both' && desk.dataset.view !== mode) {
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

function setupDivider(begin, finish) {
  const divider = document.getElementById('paper-divider');
  const original = panes.querySelector('.original');
  const key = desk.classList.contains('wordvec') ? 'xhd.wordvec.split' : 'xhd.paper.split';
  let drag;
  function limits() {
    const width = panes.clientWidth;
    const minimum = parseFloat(getComputedStyle(panes).getPropertyValue('--pane-min-px')) || 320;
    const min = Math.min(minimum / width, .4) * 100;
    return [min, 100 - min - 100 / width];
  }
  function setWidth(percent) {
    const [min,max] = limits();
    const value = Math.max(min, Math.min(percent,max));
    panes.style.setProperty('--paper-width',value+'%');
  }
  function save() {
    const value = panes.style.getPropertyValue('--paper-width');
    try {
      if (value) localStorage.setItem(key,value);
      else localStorage.removeItem(key);
    } catch {}
  }
  function reset() {
    panes.style.removeProperty('--paper-width');
    save();
  }
  try {
    const value = parseFloat(localStorage.getItem(key));
    if (value > 0 && value < 100) panes.style.setProperty('--paper-width',value+'%');
  } catch {}
  const observer = new ResizeObserver(() => {
    if (!divider.offsetWidth) return;
    const percent = Math.round(original.offsetWidth/panes.clientWidth*100);
    const [min,max] = limits();
    divider.setAttribute('aria-valuemin',Math.round(min));
    divider.setAttribute('aria-valuemax',Math.round(max));
    divider.setAttribute('aria-valuenow',percent);
    divider.setAttribute('aria-valuetext','原文 '+percent+'%');
  });
  observer.observe(original);
  observer.observe(panes);
  divider.onpointerdown = event => {
    if (event.button !== 0 || !event.isPrimary || drag) return;
    divider.setPointerCapture(event.pointerId);
    drag = {id:event.pointerId, x:event.clientX, width:original.getBoundingClientRect().width};
  };
  divider.onpointermove = event => {
    if (drag?.id !== event.pointerId) return;
    const delta = event.clientX - drag.x;
    if (!panes.classList.contains('resizing')) {
      if (Math.abs(delta) < 2) return;
      recordPassage();
      begin();
      panes.classList.add('resizing');
    }
    setWidth((drag.width+delta)/panes.clientWidth*100);
  };
  // Captured pointers also finish on cancellation or outside the divider.
  divider.onlostpointercapture = event => {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    if (!panes.classList.contains('resizing')) return;
    panes.classList.remove('resizing');
    finish();
    save();
  };
  divider.ondblclick = reset;
  divider.onkeydown = event => {
    if (event.key === 'Enter') return reset();
    const step = event.shiftKey ? 5 : 1;
    const percent = original.getBoundingClientRect().width/panes.clientWidth*100;
    const choices = {ArrowLeft:percent-step,ArrowRight:percent+step,Home:0,End:100};
    if (!Object.hasOwn(choices,event.key)) return;
    event.preventDefault();
    setWidth(choices[event.key]);
    save();
  };
}

// One rendering and version-checking path for annotated and independent reading.
export function createViewer({onBrowse, onPage, onScroll, onReading, markPage, focusArea}) {
  const $ = id => document.getElementById(id);
  const viewer = $('viewer'), stack = $('pdf-pages'), status = $('paper-status');
  const doc = desk.dataset.doc, count = Number(desk.dataset.pages);
  const url = $('pdf-link').href;
  const sheets = [], active = new Map();
  let pdf, TextLayer, loadId = 0, page = 1, width = 0;
  let pendingTurn = true, startAtTop = false, lastY = 0, scrollFrame, followTimer;
  let viewerWidth = 0, viewerHeight = 0, readingAt = null;
  const sync = $('paper-sync');
  let leader = viewer, animation;
  function stopFollowing() {
    clearTimeout(followTimer);
    followTimer = null;
    cancelAnimationFrame(animation);
  }
  function follow() {
    followTimer = null;
    if (document.hidden || desk.dataset.editing || panes.classList.contains('resizing') ||
        sync?.getAttribute('aria-pressed') !== 'true') return;
    if (leader === viewer) {
      if (readingAt) onScroll(readingAt);
      return;
    }
    const r = reading.getBoundingClientRect();
    // The settings popover may still cover the reading line when sync resumes.
    const block = document.elementsFromPoint(r.left + r.width/2, r.top + r.height*readingLine)
      .find(el => el.matches('.annotation,.close-read > section,.foreword') && reading.contains(el));
    if (block) onReading(block,reading.scrollTop<=1);
  }
  function scheduleFollow(sender) {
    if (!sync) return;
    if (leader !== sender) stopFollowing();
    leader = sender;
    followTimer ??= setTimeout(follow,90);
  }
  for (const type of ['wheel','pointerdown','touchstart','keydown']) {
    reading.addEventListener(type,() => {
      aligning = false;
      if (leader !== reading) stopFollowing();
    },{passive:true});
    viewer.addEventListener(type,() => {
      if (leader !== viewer) stopFollowing();
    },{passive:true});
  }
  reading.addEventListener('scroll',() => {
    if (Math.abs(reading.scrollTop-alignedTop)<1) { aligning = false; return; }
    if (aligning || readingWidth !== reading.clientWidth || panes.classList.contains('resizing')) return;
    alignedTop = reading.scrollTop;
    scheduleFollow(reading);
  },{passive:true});
  if (sync) sync.onclick = () => {
    stopFollowing();
    const enabled = sync.getAttribute('aria-pressed') !== 'true';
    sync.setAttribute('aria-pressed',String(enabled));
    if (enabled) follow();
  };
  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }
  // Only the paper geometry lives for the whole document. The canvas, text
  // layer, pins and PDF.js resources live just around the visible pages.
  function release(number) {
    const job = active.get(number);
    if (!job) return;
    active.delete(number);
    job.task?.cancel();
    job.text?.cancel();
    job.pg?.cleanup();
    if (job.canvas) job.canvas.width = job.canvas.height = 0;
    const sheet = sheets[number];
    sheet.replaceChildren();
    delete sheet.dataset.stamp;
  }
  function reset() {
    stopFollowing();
    cancelAnimationFrame(scrollFrame);
    scrollFrame = 0;
    for (const n of active.keys()) release(n);
    stack.replaceChildren();
    sheets.length = 0;
    width = 0;
    pendingTurn = true;
    readingAt = null;
  }
  function makeSheets() {
    const fragment = document.createDocumentFragment();
    for (let n = 1; n <= count; n++) {
      const sheet = document.createElement('div');
      sheet.className = 'pdf-sheet';
      sheet.dataset.page = n;
      sheet.setAttribute('aria-label','原文第 '+n+' 页');
      sheets[n] = sheet;
      fragment.append(sheet);
    }
    stack.replaceChildren(fragment);
    message('');
  }
  function pageAt(y) {
    let lo = 1, hi = count;
    while (lo < hi) {
      const mid = (lo+hi) >> 1;
      if (sheets[mid].offsetTop + sheets[mid].offsetHeight < y) lo = mid+1;
      else hi = mid;
    }
    return lo;
  }
  function scrollToPoint(x,y) {
    viewer.scrollTo({left:x,top:y,behavior:'instant'});
    lastY = viewer.scrollTop;
  }
  function pageWidth() {
    let zoom = Number($('zoom').value);
    if ($('zoom').value === 'area') {
      const note = desk.querySelector('.annotation[aria-current=true]');
      const w = Number(note?.dataset.box?.split(',')[2]);
      const gutter = Math.max(26,(note?.dataset.id?.length || 0)*7+6)+5;
      const available = 100 * (1-2*gutter/Math.max(1,viewer.clientWidth));
      zoom = w && Number(note.dataset.page) === page ? Math.min(4,Math.max(1,available/w)) : 1;
    }
    return Math.floor(viewer.clientWidth*zoom);
  }
  function targetSheet() {
    const sheet = sheets[page];
    if (startAtTop && $('zoom').value !== 'area') {
      scrollToPoint(0,sheet.offsetTop);
    }
    else {
      focusArea(sheet,leader === reading ? readingLine : undefined);
      lastY = viewer.scrollTop;
    }
  }
  async function paint(number) {
    const sheet = sheets[number];
    const job = {};
    const live = () => active.get(number) === job;
    active.set(number,job);
    try {
      const pg = await pdf.getPage(number);
      if (!live()) {
        if (!active.has(number)) pg.cleanup();
        return;
      }
      job.pg = pg;
      const size = pg.getViewport({scale:1});
      const scale = width/size.width;
      const viewport = pg.getViewport({scale});
      // Infer the other pages' size from the first one rendered. Correct
      // mixed page formats without shifting the passage being read.
      const ratio = size.width+' / '+size.height;
      const top = sheets[page].offsetTop;
      if (!stack.style.getPropertyValue('--page-ratio')) stack.style.setProperty('--page-ratio',ratio);
      sheet.style.aspectRatio = ratio;
      const delta = sheets[page].offsetTop-top;
      if (delta) scrollToPoint(viewer.scrollLeft,viewer.scrollTop+delta);
      if (number === page && pendingTurn) targetSheet();
      queueWindow();
      const density = Math.min(Math.max(1.5,devicePixelRatio),3,4096/Math.max(width,viewport.height),
                               Math.sqrt(8000000/(width*viewport.height)));
      const canvas = job.canvas = document.createElement('canvas');
      canvas.width = Math.ceil(width*density);
      canvas.height = Math.ceil(viewport.height*density);
      canvas.setAttribute('aria-label',sheet.getAttribute('aria-label'));
      let context = canvas.getContext('2d',{alpha:false});
      if (!context) {
        canvas.width = Math.ceil(canvas.width/2);
        canvas.height = Math.ceil(canvas.height/2);
        context = canvas.getContext('2d',{alpha:false});
      }
      if (!context) throw Error('canvas');
      job.task = pg.render({canvasContext:context, viewport,
        transform:[canvas.width/width,0,0,canvas.height/viewport.height,0,0]});
      await job.task.promise;
      if (!live()) return;
      job.task = null;
      const layer = document.createElement('div');
      layer.className = 'original-text';
      layer.style.setProperty('--total-scale-factor',scale);
      sheet.dataset.stamp = [loadId,number,width].join('/');
      sheet.replaceChildren(canvas,layer);
      markPage(sheet,number);
      if (number === page && pendingTurn) {
        targetSheet();
        pendingTurn = false;
      }
      try {
        job.text = new TextLayer({textContentSource:pg.streamTextContent(),container:layer,viewport});
        await job.text.render();
        if (!live()) return;
        job.text = null;
        markPage(sheet,number);
        if (number === page && !readingAt && $('zoom').value === 'area') targetSheet();
      } catch { layer.remove(); }
    } catch (e) {
      if (live()) {
        sheet.textContent = '第 '+number+' 页显示失败，可从「更多」打开原文 PDF。';
        if (number === page) pendingTurn = false;
      }
    }
  }
  function renderWindow() {
    if (!pdf || !width || document.hidden || panes.classList.contains('resizing')) return;
    const first = Math.max(1,pageAt(viewer.scrollTop)-1);
    const last = Math.min(count,pageAt(viewer.scrollTop+viewer.clientHeight)+1);
    for (const n of active.keys()) {
      if (n !== page && (n < first || n > last)) release(n);
    }
    if (!active.has(page)) paint(page);
    for (let n = first; n <= last; n++) if (!active.has(n)) paint(n);
  }
  function queueWindow() {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(() => {
      scrollFrame = 0;
      renderWindow();
    });
  }
  function selectSheet() {
    const old = $('sheet');
    if (old !== sheets[page]) {
      old?.removeAttribute('id');
      sheets[page].id = 'sheet';
    }
  }
  let dragAnchor;
  function reflow() {
    if (!pdf || document.hidden || !viewer.clientWidth) return;
    if (!sheets.length) makeSheets();
    const next = pageWidth();
    const sheet = sheets[page];
    // During startup the reader can briefly be a tiny frame. Until the
    // reader scrolls, the requested page or note is the only valid anchor.
    const preview = panes.classList.contains('resizing');
    const anchor = dragAnchor || (readingAt && width && sheet.offsetHeight
      ? [(viewer.scrollLeft+viewerWidth/2)/width,
         Math.max(0,Math.min(1,(lastY+viewerHeight*readingLine-sheet.offsetTop)/sheet.offsetHeight))] : null);
    // Stretch the existing canvases while dragging. Render once at the
    // final resolution, using the original passage as a stable anchor.
    dragAnchor = preview ? anchor : null;
    if (!preview && next !== width) {
      for (const n of active.keys()) release(n);
      width = next;
    }
    stack.style.width = next+'px';
    viewerWidth = viewer.clientWidth;
    viewerHeight = viewer.clientHeight;
    selectSheet();
    if (anchor) scrollToPoint(anchor[0]*next-viewerWidth/2,sheet.offsetTop+anchor[1]*sheet.offsetHeight-viewerHeight*readingLine);
    else {
      if (!preview && sheet.dataset.stamp) markPage(sheet,page);
      targetSheet();
      pendingTurn = !sheet.dataset.stamp;
    }
    renderWindow();
  }
  function changePage(number) {
    page = number;
    $('page-num').value = page;
    $('page-back').disabled = page===1;
    $('page-next').disabled = page===count;
    $('pdf-link').href = url+'#page='+page;
    onPage(page);
  }
  function turn(p, top = false, fromNotes = false) {
    stopFollowing();
    const previous = viewer.scrollTop, oldWidth = width;
    if (!fromNotes) leader = viewer;
    readingAt = null;
    startAtTop = top;
    pendingTurn = true;
    changePage(Math.max(1,Math.min(count,Math.round(Number(p)) || page)));
    reflow();
    // Only ease short moves on already rendered pages. Record every frame
    // as programmatic so it never moves the notes the reader is scrolling.
    const delta = viewer.scrollTop-previous;
    if (desk.dataset.view==='notes' || !fromNotes || top || pendingTurn || width !== oldWidth || reducedMotion.matches ||
        Math.abs(delta)<2 || Math.abs(delta)>viewer.clientHeight) return;
    const start = performance.now(), x = viewer.scrollLeft;
    function step(now) {
      const t = Math.min(1,Math.max(0,(now-start)/160));
      scrollToPoint(x,previous+delta*(1-(1-t)**3));
      if (t<1) animation = requestAnimationFrame(step);
    }
    step(start);
  }
  // Never call turn() in response to scrolling. Only explicit navigation
  // positions the PDF; the wheel and touchpad retain native momentum.
  let pointerX;
  viewer.addEventListener('pointermove',event => {
    if (event.pointerType === 'mouse') pointerX = event.clientX;
  });
  viewer.addEventListener('pointerleave',() => { pointerX = undefined; });
  viewer.addEventListener('scroll',() => {
    if (!pdf || !width || document.hidden || viewer.scrollTop === lastY) return;
    lastY = viewer.scrollTop;
    pendingTurn = false;
    const atEnd = lastY + viewer.clientHeight >= viewer.scrollHeight - 1;
    const y = atEnd ? viewer.scrollHeight - 1 : lastY + viewerHeight*readingLine;
    const number = pageAt(y);
    const sheet = sheets[number];
    if (number !== page) {
      changePage(number);
      selectSheet();
    }
    readingAt = {number, y:(y-sheet.offsetTop)/sheet.offsetHeight,
      x:pointerX === undefined ? (viewer.scrollLeft+viewer.clientWidth/2)/width : (pointerX-sheet.getBoundingClientRect().left)/width, top:lastY<=1};
    queueWindow();
    scheduleFollow(viewer);
  },{passive:true});
  document.addEventListener('visibilitychange',() => {
    if (!document.hidden) return reflow();
    for (const [number,job] of active) if (!job.canvas || job.task) release(number);
  });
  window.addEventListener('pageshow',reflow);
  $('page-back').onclick = () => onBrowse(page-1);
  $('page-next').onclick = () => onBrowse(page+1);
  $('page-num').onchange = e => onBrowse(e.target.value);
  $('page-num').onkeydown = e => { if (e.key==='Enter' && !e.isComposing && e.keyCode!==229) e.target.blur(); };
  $('zoom').onchange = reflow;
  setupDivider(stopFollowing,reflow);
  new ResizeObserver(() => {
    if (viewer.clientWidth !== viewerWidth) reflow();
    else viewerHeight = viewer.clientHeight;
  }).observe(viewer);
  async function openPaper(file) {
    const id = ++loadId;
    reset();
    stack.style.removeProperty("--page-ratio");
    const old = pdf;
    pdf = null;
    message(file ? '正在打开本地文件…' : '正在读取论文原文…');
    const timer = setTimeout(() => {
      if (id===loadId) message('加载较慢，可从顶部「更多」下载 '+doc+'，再用「打开本地 PDF」打开。');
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
      reflow();
    } catch (error) {
      if (id!==loadId) return;
      console.warn('PDF',error);
      if (old) { pdf = old; reflow(); alert('打开失败，请核对原文版本 '+doc+'，应有 '+count+' 页。'); return; }
      message((['pages','version'].includes(error.message)?'原文与批注版本不符。':'无法读取原文。')+'请从顶部「更多」下载 '+doc+'，用「打开本地 PDF」打开同一版本。文件仅在浏览器内读取。');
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
