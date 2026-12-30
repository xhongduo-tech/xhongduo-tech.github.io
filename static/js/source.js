import {alignNote, createViewer, revealPane, rememberURL, scrollNotes} from './paper-viewer.js';

const $ = id => document.getElementById(id);
const {doc, hash, pages} = $('main').dataset;
const key = 'xhd.source.'+doc+'.'+hash;
const field = $('page-memo');
const menus = document.querySelectorAll('.source-jumps nav, .close-read, #memo-pages');
let current = 1, initial = 1, memoPage = 1;
const notes = new Map();
try {
  initial = Number(localStorage.getItem(key+'.page')) || 1;
  for (let p = 1; p <= Number(pages); p++) {
    const text = localStorage.getItem(key+'.note.'+p);
    if (text) notes.set(p, text);
  }
} catch {
  $('saved').textContent = '浏览器存储不可用，离开前请导出笔记。';
}

const sorted = () => [...notes.keys()].sort((a,b) => a-b);
function noteLinks() {
  $('export').disabled = !notes.size;
  $('memo-pages').replaceChildren(...sorted().map(p => {
    const b = document.createElement('button');
    b.dataset.page = p;
    b.textContent = '笔记 · P.'+p;
    b.setAttribute('aria-current', String(p===current));
    return b;
  }));
}
function showMemo() {
  memoPage = current;
  field.value = notes.get(memoPage) || '';
  $('page-title').textContent = '第 '+memoPage+' 页笔记';
}
// Scrolling the PDF while typing must not replace or reassign the draft.
field.onblur = showMemo;
function onPage(p) {
  current = p;
  if (document.activeElement !== field) showMemo();
  $('source-position').textContent = 'P.'+p+' / '+pages;
  for (const b of document.querySelectorAll('.source-jumps [data-page], .close-read [data-page]')) {
    b.setAttribute('aria-current',String(Number(b.dataset.page)===p));
  }
  noteLinks();
  try { localStorage.setItem(key+'.page',p); } catch {}
  rememberURL('#page='+p);
}
field.oninput = () => {
  const text = field.value;
  const exists = notes.has(memoPage);
  if (text) notes.set(memoPage,text);
  else notes.delete(memoPage);
  if (notes.has(memoPage)!==exists) noteLinks();
  try {
    const id = key+'.note.'+memoPage;
    if (text) localStorage.setItem(id,text);
    else localStorage.removeItem(id);
    $('saved').textContent = '第 '+memoPage+' 页'+(text ? '已保存在此浏览器。' : '笔记已清空。');
  } catch {
    $('saved').textContent = '无法保存到浏览器，请在离开前导出笔记。';
  }
};
$('export').onclick = () => {
  const title = document.querySelector('.foreword strong').textContent;
  const url = $('pdf-link').href.split('#')[0];
  const chapters = sorted().map(p => '## [第 '+p+' 页]('+url+'#page='+p+')\n\n'+notes.get(p));
  const blob = new Blob([['# '+title, 'SHA-256  '+hash, ...chapters].join('\n\n')+'\n'],{type:'text/markdown;charset=utf-8'});
  const link = document.createElement('a');
  link.download = doc+'-notes.md';
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),2000);
};
document.querySelector('.note-prompts').onclick = e => {
  const button = e.target.closest('[data-prompt]');
  if (!button) return;
  const prompt = '### '+button.textContent+' · '+button.dataset.prompt;
  const existing = field.value.split('\n').indexOf(prompt);
  if (existing === -1) {
    field.value += (field.value ? '\n\n' : '') + prompt + '\n';
    field.dispatchEvent(new Event('input'));
  }
  const start = field.value.indexOf(prompt) + prompt.length + 1;
  field.focus({preventScroll:true});
  field.setSelectionRange(start,start);
};
$('write-memo').onclick = () => {
  field.focus({preventScroll:true});
  field.scrollIntoView({block:'center'});
};
// Evidence lookup is opt-in. Keep the original selectable and restore the user's
// previous magnification on ordinary page navigation.
let match, previousZoom;
function clearLookup() {
  document.querySelector('.literal-hit')?.remove();
  match?.removeAttribute('aria-current');
  match = null;
  if (previousZoom) $('zoom').value = previousZoom;
  previousZoom = null;
}
$('zoom').addEventListener('change', () => { previousZoom = null; });
function markPage(sheet,number) {
  sheet.querySelector('.literal-hit')?.remove();
  if (!match || Number(match.hash.slice(6)) !== number) return;
  const [left,top,width,height] = match.dataset.box.split(',').map(x => x+'%');
  const hit = document.createElement('div');
  hit.className = 'literal-hit';
  hit.setAttribute('aria-hidden','true');
  Object.assign(hit.style,{left,top,width,height});
  sheet.append(hit);
}
function focusArea(sheet) {
  const viewer = $('viewer'), hit = sheet.querySelector('.literal-hit');
  if (!hit) return viewer.scrollTo(0,sheet.offsetTop);
  const r = hit.getBoundingClientRect(), area = viewer.getBoundingClientRect();
  viewer.scrollBy(r.left + r.width/2 - area.left - viewer.clientWidth/2,
                  r.top + r.height/2 - area.top - viewer.clientHeight/2);
}
const sections = [...document.querySelectorAll('.close-read > section > button[data-page]')];
let followed;
function follow({number,top}) {
  if (document.activeElement === field) return;
  const section = sections.filter(b => Number(b.dataset.page)<=number)
    .sort((a,b) => Number(b.dataset.page)-Number(a.dataset.page))[0]?.parentElement;
  if (top) {
    scrollNotes(0);
    followed = null;
  } else if (section && section !== followed) {
    followed = section;
    alignNote(section,true);
  }
}
function followNotes(block,top) {
  if (document.activeElement === field) return;
  const target = top ? 1 : Number(block.querySelector(':scope > button[data-page]')?.dataset.page);
  if (!target) return;
  followed = top ? null : block;
  if (!top && current===target) return;
  clearLookup();
  renderPage(target,top,true);
}
const renderPage = createViewer({onPage, onScroll:follow, onReading:followNotes, onBrowse:p => turn(p), markPage, focusArea});
function turn(p) {
  followed = null;
  clearLookup();
  renderPage(p);
}
document.querySelector('.close-read')?.addEventListener('click', e => {
  const link = e.target.closest('a[data-box], a[data-page]');
  if (!link || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  revealPane('pdf',$('viewer'));
  if (link.dataset.page) return turn(Number(link.dataset.page));
  document.querySelector('.literal-hit')?.remove();
  match?.removeAttribute('aria-current');
  match = link;
  match.setAttribute('aria-current','true');
  const zoom = $('zoom');
  if (zoom.value === '1') {
    previousZoom = zoom.value;
    const width = $('viewer').clientWidth;
    zoom.value = width < 430 ? '4' : width < 680 ? '3' : '2';
  }
  renderPage(Number(link.hash.slice(6)));
});
for (const menu of menus) menu.onclick = e => {
  const target = e.target.closest('button[data-page]');
  if (!target) return;
  if (menu.id !== 'memo-pages') revealPane('pdf',$('viewer'));
  turn(Number(target.dataset.page));
  if (menu.id === 'memo-pages') field.focus({preventScroll:true});
};
function hashPage() {
  return Number(/^#page=(\d+)$/.exec(location.hash)?.[1]);
}
window.addEventListener('hashchange',()=>turn(hashPage() || 1));
turn(hashPage() || initial);
