const $ = id => document.getElementById(id);
const notes = [...document.querySelectorAll('.annotation')];
const pane = document.querySelector('.annotation-scroll');
const viewer = $('viewer'), sheet = $('sheet'), status = $('paper-status');
const doc = $('main').dataset.doc, count = Number($('main').dataset.pages);
const url = $('pdf-link').href, key = 'xhd.paper.' + doc;
const pageOf = i => Number(notes[i].dataset.page);
const boxOf = i => notes[i].dataset.box.split(',').map(Number);
let pdf, TextLayer, task, revision = 0, loadId = 0, current = 0, page = 1;
let memo = {};
try { memo = JSON.parse(localStorage.getItem(key+'.notes')) || {}; } catch {}
function save(id, value) {
  try { localStorage.setItem(key+id, JSON.stringify(value)); return true; } catch { return false; }
}
function message(s) {
  status.textContent = s;
  status.hidden = !s;
}
function focusArea() {
  if (page !== pageOf(current)) {
    viewer.scrollTo(0,0);
    return;
  }
  const [x,y,w,h] = boxOf(current);
  const axis = (start,size,total,visible) =>
    start*total/100 - Math.max(14,(visible - size*total/100)/2);
  viewer.scrollTo(axis(x,w,sheet.clientWidth,viewer.clientWidth),axis(y,h,sheet.clientHeight,viewer.clientHeight));
}
function markPage() {
  sheet.querySelectorAll('button').forEach(b => b.remove());
  if ($('marks').getAttribute('aria-pressed') === 'false') return;
  notes.forEach((n,i) => {
    if (pageOf(i) !== page) return;
    const b = document.createElement('button');
    const [x,y,w,h] = boxOf(i);
    b.className = 'highlight';
    b.style.cssText = 'left:'+x+'%;top:'+y+'%;width:'+w+'%;height:'+h+'%';
    b.dataset.num = i+1;
    b.setAttribute('aria-label',n.querySelector('h2').textContent);
    b.setAttribute('aria-current',String(i===current));
    b.onclick = () => choose(i);
    sheet.appendChild(b);
  });
}
async function render() {
  if (!pdf) return;
  const id = ++revision;
  task?.cancel();
  const width = Math.floor(viewer.clientWidth * Number($('zoom').value));
  const stamp = [loadId,page,width].join('/');
  if (sheet.dataset.stamp === stamp) { markPage(); focusArea(); return; }
  sheet.replaceChildren();
  delete sheet.dataset.stamp;
  try {
    const pg = await pdf.getPage(page);
    if (id !== revision) return;
    const scale = width/pg.getViewport({scale:1}).width;
    const viewport = pg.getViewport({scale});
    const ratio = Math.min(Math.max(1.5,devicePixelRatio),2.5,Math.sqrt(14000000/(width*viewport.height)));
    const canvas = document.createElement('canvas');
    canvas.width = Math.ceil(width*ratio);
    canvas.height = Math.ceil(viewport.height*ratio);
    canvas.setAttribute('aria-label','原文第 '+page+' 页');
    task = pg.render({canvasContext:canvas.getContext('2d'), viewport,transform:[ratio,0,0,ratio,0,0]});
    await task.promise;
    if (id !== revision) return;
    message('');
    sheet.style.width = width+'px';
    sheet.dataset.stamp = stamp;
    const layer = document.createElement('div');
    layer.className = 'original-text';
    layer.style.setProperty('--total-scale-factor',scale);
    sheet.replaceChildren(canvas,layer);
    markPage();
    focusArea();
    // Keep the canvas and annotations usable even on scanned or malformed pages.
    try {
      const text = new TextLayer({textContentSource:pg.streamTextContent(),container:layer,viewport});
      await text.render();
    } catch { layer.remove(); }
  } catch (e) {
    if (id === revision) message('本页显示失败，请点「原文」对照本页。');
  }
}
function turn(p) {
  page = Math.max(1,Math.min(count,Math.round(Number(p)) || page));
  $('page-num').value = page;
  $('page-back').disabled = page===1;
  $('page-next').disabled = page===count;
  $('pdf-link').href = url+'#page='+page;
  render();
}
function choose(i, scroll=true) {
  if (!notes[i]) return;
  current = i;
  notes.forEach((n,k) => n.setAttribute('aria-current',String(i===k)));
  $('note-num').value = i;
  $('note-back').disabled = !i;
  $('note-next').disabled = i===notes.length-1;
  if (scroll) pane.scrollTop += notes[i].getBoundingClientRect().top-pane.getBoundingClientRect().top-10;
  turn(pageOf(i));
  save('.cursor',i);
  if (scroll) history.replaceState(null,'','#note-'+(i+1));
}
notes.forEach((n,i) => n.onclick = e => {
  if (!getSelection()?.isCollapsed && !e.target.closest('button')) return;
  choose(i);
});
$('note-back').onclick = () => choose(current-1);
$('note-next').onclick = () => choose(current+1);
$('note-num').onchange = e => choose(Number(e.target.value));
$('page-back').onclick = () => turn(page-1);
$('page-next').onclick = () => turn(page+1);
$('page-num').onchange = e => turn(e.target.value);
$('page-num').onkeydown = e => { if (e.key==='Enter') e.target.blur(); };
$('zoom').onchange = render;
$('marks').onclick = e => {
  const b = e.currentTarget;
  b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');
  markPage();
};
new ResizeObserver(render).observe(viewer);
let start = 0;
try { start = Number(localStorage.getItem(key+'.cursor')); } catch {}
if (location.hash.startsWith('#note-')) start = Number(location.hash.slice(6))-1;
if (!notes[start]) start = 0;
choose(start,!!start);
window.addEventListener('hashchange', () => {
  if (!location.hash.startsWith('#note-')) return;
  choose(Number(location.hash.slice(6))-1);
});
$('memo-open').onclick = () => {
  $('memo-title').textContent = '批注 '+(current+1)+' · '+notes[current].querySelector('h2').textContent;
  $('memo-body').value = memo[current]?.text || '';
  $('saved').textContent = '笔记按批注保存，仅保留在当前浏览器。';
  $('memo').showModal();
};
$('memo-body').oninput = e => {
  memo[current] = {page:pageOf(current),note:current+1,heading:notes[current].querySelector('h2').textContent,text:e.target.value};
  $('saved').textContent = save('.notes',memo) ? '已保存到当前浏览器。' : '无法保存，请导出笔记。';
};
$('export').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({doc,url,notes:Object.values(memo)},null,2)],{type:'application/json'}));
  a.download = doc+'.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
};
async function openPaper(file) {
  const id = ++loadId;
  ++revision;
  task?.cancel();
  const old = pdf;
  pdf = null;
  sheet.replaceChildren();
  message(file ? '正在打开本地文件…' : '正在读取 arXiv 原文…');
  const timer = setTimeout(() => {
    if (id===loadId) message('加载较慢，可点「原文」下载 '+doc+'，再用「本地 PDF」打开。');
  },12000);
  try {
    const root = new URL('../vendor/pdfjs/',import.meta.url);
    const lib = await import(new URL('pdf.min.mjs',root));
    TextLayer = lib.TextLayer;
    lib.GlobalWorkerOptions.workerSrc = new URL('pdf.worker.min.mjs',root).href;
    const input = file ? {data:await file.arrayBuffer()} : {url};
    if (file && crypto.subtle) {
      const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256',input.data));
      const digest = [...bytes].map(n=>n.toString(16).padStart(2,'0')).join('');
      if (digest!==$('main').dataset.hash) throw Error('version');
    }
    const next = await lib.getDocument({...input, wasmUrl:new URL('wasm/',root).href,
      standardFontDataUrl:new URL('standard_fonts/',root).href, isEvalSupported:false,enableXfa:false}).promise;
    if (id!==loadId) { next.destroy(); return; }
    if (next.numPages!==count) { next.destroy(); throw Error('pages'); }
    pdf = next;
    message('');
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
