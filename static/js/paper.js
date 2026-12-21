const $ = id => document.getElementById(id);
const notes = [...document.querySelectorAll('.annotation')];
const pane = document.querySelector('.annotation-scroll');
const viewer = $('viewer'), sheet = $('sheet'), status = $('paper-status');
const doc = $('main').dataset.doc, count = Number($('main').dataset.pages);
const url = $('pdf-link').href, key = 'xhd.paper.' + doc;
const pageOf = i => Number(notes[i].dataset.page);
const byPage = new Map();
notes.forEach((_, i) => {
  const p = pageOf(i);
  if (!byPage.has(p)) byPage.set(p, []);
  byPage.get(p).push(i);
});
// The persistent ID survives insertions. Only the visible ordinals change.
const pinOf = i => Number(notes[i].dataset.id);
const indexOf = id => notes.findIndex(n => n.dataset.id === String(id));
const boxOf = i => notes[i].dataset.box.split(',').map(Number);
let pdf, TextLayer, task, revision = 0, loadId = 0, current = 0, page = 1;
let memo = {};
const finder = $('finder');
function searchNotes(){
  const query = $('find-query').value.toLowerCase().replace(/\s/g,'');
  const kind = $('find-kind').value;
  const results = $('found-notes');
  results.replaceChildren();
  notes.forEach((note,i) => {
    if (kind && note.dataset.kind !== kind) return;
    if (query && !note.textContent.toLowerCase().replace(/\s/g,'').includes(query)) return;
    const row = document.createElement('button');
    const label = document.createElement('small');
    label.textContent = note.querySelector('.pin').textContent;
    row.append(label, note.querySelector('h2').textContent);
    row.onclick = () => {
      finder.close();
      choose(i);
      note.querySelector('.pin').focus({preventScroll:true});
    };
    results.append(row);
  });
  $('found-count').textContent = results.childElementCount+' / '+notes.length+' 处批注';
  results.scrollTop = 0;
}
$('find-note').onclick = () => {
  searchNotes();
  finder.showModal();
  $('find-query').focus();
};
$('find-query').oninput = $('find-kind').onchange = searchNotes;
$('find-query').onkeydown = e => {
  if (!e.isComposing && e.key==='Enter') $('found-notes').firstElementChild?.click();
};
const copy = $('copy-impl');
if (copy) copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(document.querySelector('.implementation code').textContent);
    copy.textContent = '已复制';
  } catch {
    copy.textContent = '请选中代码手动复制';
  }
  setTimeout(() => { copy.textContent = '复制代码'; }, 2300);
};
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
  const badges = [], marks = [];
  const width = sheet.clientWidth, height = sheet.clientHeight;
  const indices = byPage.get(page) || [];
  // Give the selected note first choice of space in the margin.
  for (const i of indices.includes(current) ? [current, ...indices.filter(i => i !== current)] : indices) {
    const n = notes[i];
    const b = document.createElement('button');
    const [x,y,w,h] = boxOf(i);
    b.className = 'highlight';
    b.style.cssText = 'left:'+x+'%;top:'+y+'%;width:'+w+'%;height:'+h+'%';
    b.dataset.num = i+1;
    const badgeWidth = Math.max(22, 7 * b.dataset.num.length + 5);
    const badgeHeight = Math.min(22, Math.max(14, Math.floor(h * height/100) - 2));
    const left = Math.max(0, x * width/100 - badgeWidth);
    const start = y * height/100;
    const ideal = Math.min(start, height - badgeHeight);
    const limit = Math.max(ideal, start + h * height/100 - badgeHeight);
    // A number floating next to the wrong row is worse than a plain outline.
    // Keep every outline clickable, even when only the active label fits.
    const top = [ideal, ...badges.map(r => r.bottom + 2)].sort((a,b) => a-b)
      .find(t => t>=ideal && t<=limit && !badges.some(r =>
        r.left < left+badgeWidth+1 && r.right+1 > left &&
        r.top < t+badgeHeight+1 && r.bottom+1 > t));
    if (top !== undefined) {
      badges.push({left, top, right:left+badgeWidth, bottom:top+badgeHeight});
      b.style.setProperty('--badge-offset', (top-start)+'px');
      b.style.setProperty('--badge-x', (left-x*width/100)+'px');
      b.style.setProperty('--badge-width', badgeWidth+'px');
      b.style.setProperty('--badge-height', badgeHeight+'px');
    } else b.classList.add('outline-only');
    b.setAttribute('aria-label',n.querySelector('h2').textContent);
    b.setAttribute('aria-current',String(i===current));
    b.onclick = () => choose(i);
    marks.push({button:b,area:w*h});
  }
  // Smaller selections sit above enclosing regions, all numbered tabs above the selections.
  for (const mark of marks.sort((a,b) => b.area-a.area)) sheet.appendChild(mark.button);
}
async function render() {
  if (!pdf) return;
  const width = Math.floor(viewer.clientWidth * Number($('zoom').value));
  if (!width) return;
  const id = ++revision;
  task?.cancel();
  const stamp = [loadId,page,width].join('/');
  if (sheet.dataset.stamp === stamp) { markPage(); focusArea(); return; }
  // Keep the current page visible during a resize. Never retain another page's pins.
  if (!sheet.dataset.stamp?.startsWith(loadId+'/'+page+'/')) {
    sheet.replaceChildren();
    delete sheet.dataset.stamp;
  }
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
  if (current !== i) notes[current].setAttribute('aria-current','false');
  current = i;
  notes[i].setAttribute('aria-current','true');
  $('note-num').value = i;
  $('note-back').disabled = !i;
  $('note-next').disabled = i===notes.length-1;
  if (scroll) pane.scrollTop += notes[i].getBoundingClientRect().top-pane.getBoundingClientRect().top-10;
  turn(pageOf(i));
  save('.cursor',pinOf(i)-1);
  if (scroll) history.replaceState(null,'','#note-'+pinOf(i));
}
notes.forEach((n,i) => n.onclick = e => {
  if (e.target.closest('.paper-lab')) return;
  if (!getSelection()?.isCollapsed && !e.target.closest('button')) return;
  if (current === i && pageOf(i) === page && !e.target.closest('button')) return;
  choose(i);
});
document.querySelectorAll('[data-jump]').forEach(button => button.onclick = () => {
  const id = button.dataset.jump;
  if (['intro', 'compare', 'code'].includes(id)) {
    const to = pane.querySelector({intro:'.foreword',compare:'.afterword',code:'.implementation'}[id]);
    if (id === 'intro') {
      choose(0,false);
      history.replaceState(null,'',location.pathname+location.search);
    }
    to.tabIndex = -1;
    to.focus({preventScroll:true});
    pane.scrollTop = to.offsetTop;
    return;
  }
  const i = Number(id);
  choose(i);
  notes[i].querySelector('.pin').focus({preventScroll:true});
  if (button.hasAttribute('data-example') && notes[i].querySelector('.worked')) {
    pane.scrollTop = notes[i].querySelector('.worked').offsetTop - 10;
  }
});
$('note-back').onclick = () => choose(current-1);
$('note-next').onclick = () => choose(current+1);
$('note-num').onchange = e => choose(Number(e.target.value));
function browse(p) {
  const target = Math.max(1, Math.min(count, Math.round(Number(p)) || page));
  const first = byPage.get(target)?.[0];
  if (first === undefined) turn(target);
  else choose(first);
}
$('page-back').onclick = () => browse(page-1);
$('page-next').onclick = () => browse(page+1);
$('page-num').onchange = e => browse(e.target.value);
$('page-num').onkeydown = e => { if (e.key==='Enter') e.target.blur(); };
$('zoom').onchange = render;
$('marks').onclick = e => {
  const b = e.currentTarget;
  b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');
  markPage();
};
let viewerWidth = 0;
new ResizeObserver(() => {
  if (viewer.clientWidth !== viewerWidth) {
    viewerWidth = viewer.clientWidth;
    render();
  } else if (pdf && sheet.dataset.stamp) focusArea();
}).observe(viewer);
let start = 0;
try {
  const cursor = localStorage.getItem(key+'.cursor');
  if (cursor !== null) start = indexOf(Number(cursor)+1);
} catch {}
if (location.hash.startsWith('#note-')) start = indexOf(location.hash.slice(6));
if (!notes[start]) start = 0;
choose(start,!!start);
window.addEventListener('hashchange', () => {
  if (!location.hash.startsWith('#note-')) return;
  choose(indexOf(location.hash.slice(6)));
});
$('memo-open').onclick = () => {
  $('memo-title').textContent = '批注 '+(current+1)+' · '+notes[current].querySelector('h2').textContent;
  $('memo-body').value = memo[pinOf(current)-1]?.text || '';
  $('saved').textContent = '笔记按批注保存，仅保留在当前浏览器。';
  $('memo').showModal();
};
$('memo-body').oninput = e => {
  memo[pinOf(current)-1] = {page:pageOf(current),note:current+1,id:pinOf(current),heading:notes[current].querySelector('h2').textContent,text:e.target.value};
  $('saved').textContent = save('.notes',memo) ? '已保存到当前浏览器。' : '无法保存，请导出笔记。';
};
$('export').onclick = () => {
  const a = document.createElement('a');
  const entries = Object.entries(memo).map(([k,v]) => {
    const id = Number(k)+1, i = indexOf(id);
    return i < 0 ? v : {...v,id,note:i+1,page:pageOf(i),heading:notes[i].querySelector('h2').textContent};
  });
  a.href = URL.createObjectURL(new Blob([JSON.stringify({doc,url,notes:entries},null,2)],{type:'application/json'}));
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
