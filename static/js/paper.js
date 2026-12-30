import {alignNote, createViewer, revealPane, rememberURL, scrollNotes} from './paper-viewer.js';
const $ = id => document.getElementById(id);
const notes = [...document.querySelectorAll('.annotation')];
const pane = document.querySelector('.annotation-scroll');
const viewer = $('viewer');
const bilingual = $('main').classList.contains('wordvec');
const chinese = () => bilingual && $('main').dataset.view==='notes';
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
let current = 0, page = 1;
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
$('find-kind').onchange = searchNotes;
let composing = false;
$('find-query').oncompositionstart = () => { composing = true; };
$('find-query').oncompositionend = () => { composing = false; searchNotes(); };
$('find-query').oninput = e => { if (!composing && !e.isComposing) searchNotes(); };
$('find-query').onkeydown = e => {
  if (!composing && !e.isComposing && e.keyCode!==229 && e.key==='Enter') $('found-notes').firstElementChild?.click();
};
finder.onclose = () => { composing = false; };
const copy = $('copy-impl');
if (copy) {
  const block = $('impl-block'), dialog = $('impl-detail'), expand = $('expand-impl');
  const pre = block.querySelector('pre');
  let position;
  $('wrap-impl').onclick = e => {
    e.currentTarget.setAttribute('aria-pressed', String(pre.classList.toggle('wrapped')));
  };
  expand.onclick = () => {
    if (dialog.open) return dialog.close();
    position = [pane.scrollTop, pre.scrollLeft, pre.scrollTop];
    dialog.append(block);
    expand.textContent = '关闭';
    expand.removeAttribute('aria-haspopup');
    dialog.showModal();
    pre.scrollTo(position[1],position[2]);
    pre.focus({preventScroll:true});
  };
  dialog.onclose = () => {
    dialog.before(block);
    expand.textContent = '放大';
    expand.setAttribute('aria-haspopup', 'dialog');
    expand.focus({preventScroll:true});
    scrollNotes(position[0]);
    pre.scrollTo(position[1],position[2]);
  };
}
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
function focusArea(sheet,readingLine) {
  if (page !== pageOf(current)) {
    viewer.scrollTo(0,sheet.offsetTop);
    return;
  }
  const [x,y,w,h] = boxOf(current);
  const axis = (start,size,total,visible,line=.5) =>
    start*total/100 - Math.max(14,visible*line - size*total/200);
  let top = axis(y,h,sheet.clientHeight,viewer.clientHeight,readingLine);
  // A table label can sit above the box, a figure caption below its first screen.
  const mark = sheet.querySelector('.highlight[aria-current=true][data-localized]');
  if (mark && $('zoom').value === 'area') {
    const offset = parseFloat(mark.style.getPropertyValue('--badge-offset')) || 0;
    const badgeTop = mark.offsetTop + offset;
    top = Math.min(badgeTop - 6,Math.max(top,badgeTop + 42 - viewer.clientHeight));
  }
  // A paragraph at the top of the next page can sit level with its note.
  // Explicit jumps still start no earlier than the requested page.
  viewer.scrollTo(axis(x,w,sheet.clientWidth,viewer.clientWidth),sheet.offsetTop + (readingLine ? top : Math.max(0,top)));
}
// A PDF label is a better anchor than an arbitrary corner of a large diagram.
// Only use a detected caption when its number, column and neighbourhood agree.
function captionPositions(sheet) {
  const sheetRect = sheet.getBoundingClientRect();
  const positions = new Map();
  for (const span of sheet.querySelectorAll('.original-text span')) {
    const m = span.textContent.trim().match(/^(Fig(?:ure)?\.?|Table)\s*([A-Z]?\d+(?:\.\d+)?)\b/i);
    if (!m) continue;
    const key = (m[1][0].toLowerCase() === 'f' ? 'figure:' : 'table:') + m[2];
    if (!positions.has(key)) positions.set(key, []);
    const r = span.getBoundingClientRect();
    positions.get(key).push({x:r.left-sheetRect.left, y:r.top-sheetRect.top});
  }
  return positions;
}
const caption = $('paper-caption');
const hover = matchMedia('(hover:hover)');
const touch = matchMedia('(pointer:coarse)');
function showCaption(i) {
  if (bilingual) return;
  const visible = $('marks').getAttribute('aria-pressed') === 'true' && pageOf(i)===page;
  caption.hidden = !visible;
  if (!visible) return;
  const n = notes[i];
  caption.querySelector('b').textContent = (i+1)+' · '+n.dataset.kind;
  caption.querySelector('span').textContent = n.dataset.ref+'　'+n.querySelector('h2').textContent;
  caption.dataset.kind = n.dataset.kind;
  caption.onclick = () => readNote(i);
}
function readNote(i) {
  revealPane('notes',notes[i].querySelector('.pin'));
  choose(i);
}
function refreshMarks() {
  for (const sheet of viewer.querySelectorAll('.pdf-sheet[data-stamp]')) markPage(sheet,Number(sheet.dataset.page));
  showCaption(current);
}
function markPage(sheet,number) {
  const hadFocus = sheet.contains(document.activeElement);
  sheet.querySelectorAll('.highlight').forEach(b => b.remove());
  if ($('marks').getAttribute('aria-pressed') === 'false') return;
  const width = sheet.clientWidth, height = sheet.clientHeight;
  const indices = (byPage.get(number) || []).filter(i => !notes[i].hidden);
  const positions = captionPositions(sheet);
  const occupied = {left:[], right:[]};
  const fragment = document.createDocumentFragment();
  // All markers use the outside margins, including the right column on two-column pages.
  for (const i of indices.includes(current) ? [current, ...indices.filter(i => i !== current)] : indices) {
    const n = notes[i], [x,y,w,h] = boxOf(i);
    const x0 = x*width/100, x1 = (x+w)*width/100;
    const y0 = y*height/100, y1 = (y+h)*height/100;
    const side = x+w/2 > 59 ? 'right' : 'left';
    const label = positions.get(n.dataset.caption)?.find(p =>
      p.x >= x0 - .02*width && p.x <= x1 &&
      p.y >= y0 - .03*height && p.y <= y1 + .03*height);
    const b = document.createElement('button');
    b.className = 'highlight';
    b.dataset.kind = n.dataset.kind;
    b.dataset.num = i+1;
    b.dataset.side = side;
    b.dataset.form = n.dataset.caption ? 'caption' : n.dataset.kind==='公式' ? 'formula' : 'passage';
    if (label) b.dataset.localized = 'true';
    if (h > 16) b.dataset.large = '';
    b.style.cssText = 'left:'+x+'%;top:'+y+'%;width:'+w+'%;height:'+h+'%';
    const badgeWidth = Math.max(touch.matches ? 26 : 22, b.dataset.num.length*7+6);
    const badgeHeight = touch.matches ? 25 : width < 500 ? 19 : 22;
    const left = side==='right' ? Math.min(width-badgeWidth-1,x1+2) : Math.max(1,x0-badgeWidth-2);
    const ideal = Math.max(1,Math.min(height-badgeHeight-1,label?.y ?? y0));
    const top = [ideal, ...occupied[side].flatMap(t => [t+badgeHeight+2,t-badgeHeight-2])]
      .sort((a,b) => Math.abs(a-ideal)-Math.abs(b-ideal))
      .find(t => t>=Math.min(ideal,y0)-2 && t<=Math.max(ideal,y1-badgeHeight)+2 &&
        occupied[side].every(o=>Math.abs(o-t)>=badgeHeight+1));
    if (top === undefined) b.classList.add('outline-only');
    else {
      occupied[side].push(top);
      b.style.setProperty('--badge-offset', (top-y0)+'px');
      b.style.setProperty('--badge-x', (left-x0)+'px');
      b.style.setProperty('--badge-width', badgeWidth+'px');
      b.style.setProperty('--badge-height', badgeHeight+'px');
    }
    b.title = (i+1)+' · '+n.dataset.ref+' · '+n.querySelector('h2').textContent;
    b.setAttribute('aria-label',b.title);
    b.setAttribute('aria-current',String(i===current));
    b.onfocus = () => showCaption(i);
    b.onblur = () => showCaption(current);
    if (hover.matches) {
      b.onmouseenter = b.onfocus;
      b.onmouseleave = b.onblur;
    }
    if (!bilingual) b.onclick = () => readNote(i);
    else {
      const open = n.querySelector('.pin');
      b.removeAttribute('title');
      b.setAttribute('aria-label','第 '+(i+1)+' 段，中文提要 · '+open.dataset.summary);
      b.onclick = () => {
        document.querySelector('[data-pane="notes"]').click();
        choose(i);
      };
      const marker = document.createElement('span');
      marker.className = 'wv-marker';
      marker.textContent = '译';
      // Align with the first line of prose, excluding any preceding section title.
      const start = Number(open.dataset.start);
      const next = notes[i+1];
      const gap = next?.dataset.page === n.dataset.page
        ? (Number(next.querySelector('.pin').dataset.start)-start)*height/100 : Infinity;
      const size = Math.max(14,Math.min(touch.matches ? 23 : 21, Math.floor(width*.04),Math.floor(gap)-2));
      marker.style.setProperty('--size',size+'px');
      marker.style.top = (start-y)*100/h+'%';
      marker.style.left = (Math.max(1,width*Number(open.dataset.left)/100-size-4)-x0)+'px';
      b.append(marker);
      // Store each line fragment separately so native PDF selection remains intact.
      for (const [j,term] of [...n.querySelectorAll('[data-boxes]')].entries()) {
        for (const [l,t,r,d] of JSON.parse(term.dataset.boxes)) {
          const ink = document.createElement('span');
          ink.dataset.ink = term.dataset.ink;
          ink.dataset.term = j;
          ink.dataset.gloss = term.dataset.gloss;
          ink.style.cssText = 'left:'+(l-x)*100/w+'%;top:'+(t-y)*100/h+'%;width:'+r*100/w+'%;height:'+d*100/h+'%';
          b.append(ink);
        }
      }
    }
    fragment.append(b);
  }
  sheet.append(fragment);
  if (hadFocus) sheet.querySelector('.highlight[aria-current=true]')?.focus({preventScroll:true});
}
// The badge is clickable; the transparent annotation region leaves PDF text
// selection intact. A simple click selects the tightest matching region.
viewer.addEventListener('click', e => {
  if (bilingual) return; // Word2Vec handles phrase lookups without moving the page.
  const sheet = e.target.closest('.pdf-sheet');
  if (!sheet) return;
  if (e.target.closest('button') || !getSelection()?.isCollapsed || $('marks').getAttribute('aria-pressed') !== 'true') return;
  const r = sheet.getBoundingClientRect();
  const x = (e.clientX-r.left)*100/r.width, y = (e.clientY-r.top)*100/r.height;
  let hit, area=Infinity;
  for (const i of byPage.get(Number(sheet.dataset.page)) || []) {
    if (notes[i].hidden) continue;
    const [l,t,w,h] = boxOf(i);
    if (x>=l && x<=l+w && y>=t && y<=t+h && w*h < area) { hit=i; area=w*h; }
  }
  if (hit !== undefined) readNote(hit);
});

if (bilingual) {
  pane.addEventListener('click', e => {
    const ref = e.target.closest('[data-refpage]');
    if (!ref) return;
    revealPane('pdf',viewer);
    turn(Number(ref.dataset.refpage),true);
  });
}
const allNotes = notes.map((_,i) => i);
const keyNotes = allNotes.filter(i => notes[i].hasAttribute('data-key'));
const insights = allNotes.filter(i => notes[i].hasAttribute('data-insight'));
let route, navigation;
function updateNavigation() {
  // A sparse sidebar needs its own navigation without filtering PDF markers.
  navigation = bilingual && $('main').dataset.view==='both' ? insights : route;
  $('note-num').replaceChildren(...navigation.map((i, pos) =>
    new Option((pos+1)+' / '+navigation.length+'　'+notes[i].querySelector('h2').textContent,i)));
  updatePosition();
}
function updatePosition() {
  let position = navigation.length-1;
  while (position>0 && navigation[position]>current) position--;
  $('note-num').value = navigation[position];
  $('note-num').parentElement.style.setProperty('--position', (position + 1) / navigation.length * 100 + '%');
  $('note-back').disabled = !position;
  $('note-next').disabled = position===navigation.length-1;
}
function setRoute(short) {
  route = short ? keyNotes : allNotes;
  for (const n of notes) n.hidden = short && !n.hasAttribute('data-key');
  $('note-mode').textContent = short ? '重点' : '全部';
  $('note-mode').setAttribute('aria-pressed', short);
  $('note-mode').setAttribute('aria-label', short ? '当前只看重点，切换到全部批注' : '当前显示全部，切换到重点');
  $('show-all-notes').hidden = !short;
  document.querySelectorAll('[data-route]').forEach(b => b.setAttribute('aria-pressed',short === (b.dataset.route==='key')));
  updateNavigation();
}
function switchRoute(short, fromHeader=false) {
  if ((route===keyNotes) === short) return;
  const inIntro = fromHeader || pane.scrollTop < pane.querySelector('.foreword').offsetHeight-16;
  setRoute(short);
  save('.keyOnly',short);
  // Keep the current selection when expanding, or the nearest key passage when filtering.
  const nearest = route.reduce((a,b) => Math.abs(b-current)<Math.abs(a-current) ? b : a);
  choose(inIntro ? route[0] : nearest,!inIntro);
  if (inIntro) {
    scrollNotes(0);
    try { localStorage.removeItem(key+'.cursor'); } catch {}
    rememberURL(location.pathname+location.search);
  }
}
$('note-mode').onclick = () => switchRoute(route !== keyNotes);
$('show-all-notes').onclick = () => switchRoute(false);
document.querySelectorAll('[data-route]').forEach(b => b.onclick = () => switchRoute(b.dataset.route==='key',true));
let start = -1, keyOnly = false;
const turn = createViewer({onBrowse:browse, onPage:p => {page=p; showCaption(current);},
  onScroll:follow, onReading:followNotes, markPage, focusArea});
function followNotes(block,top) {
  if (bilingual && !chinese()) return;
  if (top) {
    choose(route[0],false,'notes');
    try { localStorage.removeItem(key+'.cursor'); } catch {}
    rememberURL(location.pathname+location.search);
    return;
  }
  const i = notes.indexOf(block);
  if (i<0 || (current===i && pageOf(i)===page)) return;
  choose(i,true,'notes');
}
function follow({number,x,y,top}) {
  if (top) {
    choose(route[0],false,'pdf');
    scrollNotes(0);
    try { localStorage.removeItem(key+'.cursor'); } catch {}
    rememberURL(location.pathname+location.search);
    return;
  }
  const candidates = (byPage.get(number) || []).filter(i => !notes[i].hidden);
  if (!candidates.length) return;
  // Prefer the column under the reading position. Keep the current note
  // through small reversals around the boundary between paragraphs.
  function score(i) {
    const [left,start,w,h] = boxOf(i);
    const dx = Math.max(0,left-x*100,x*100-left-w);
    const dy = Math.max(0,start-y*100,y*100-start-h);
    return dy + Math.min(6,dx*.6) + Math.abs(start+h/2-y*100)*.12 - (i===current ? .65 : 0);
  }
  const nearest = candidates.reduce((a,b) => score(b)<score(a) ? b : a);
  if (nearest !== current || (pane.scrollTop < 1 && viewer.scrollTop > viewer.clientHeight*.12))
    choose(nearest,true,'pdf');
}

function alignReading(i,following=false) {
  let note = notes[i];
  if (chinese() && note.dataset.continuation) note = notes[indexOf(note.dataset.continuation)];
  if (bilingual && $('main').dataset.view==='both') {
    // Let ordinary prose pass without interrupting a diagram. On a direct
    // jump or view change, pick the most recent explanation in reading order.
    if (following && !note.hasAttribute('data-insight')) return;
    note = notes[Number($('note-num').value)];
  }
  alignNote(note,following);
}
if (bilingual) {
  $('main').addEventListener('paperlayout', () => {
    updateNavigation();
    if (current===0) scrollNotes(0);
    else alignReading(current);
  });
  $('wv-start').onclick = () => {
    choose(0,false);
    scrollNotes(0);
    try { localStorage.removeItem(key+'.cursor'); } catch {}
    rememberURL(location.pathname+location.search);
  };
}
function choose(i, scroll=true, origin='jump') {
  if (!notes[i]) return;
  if (notes[i].hidden) setRoute(false);
  if (current !== i) notes[current].setAttribute('aria-current','false');
  current = i;
  notes[i].setAttribute('aria-current','true');
  updatePosition();
  if (scroll && origin !== 'notes') alignReading(i,origin==='pdf');
  if (origin !== 'pdf') turn(scroll ? pageOf(i) : 1,!scroll,origin==='notes');
  if (origin !== 'jump') {
    showCaption(current);
    for (const mark of viewer.querySelectorAll('.highlight'))
      mark.setAttribute('aria-current',String(Number(mark.dataset.num)===i+1));
  } else refreshMarks();
  if (scroll) {
    save('.cursor',pinOf(i)-1);
    rememberURL('#note-'+pinOf(i));
  }
}
notes.forEach((n,i) => n.onclick = e => {
  if (bilingual && !e.target.closest('.pin')) return;
  if (e.target.closest('.paper-lab')) return;
  if (!getSelection()?.isCollapsed && !e.target.closest('button')) return;
  if (current === i && pageOf(i) === page && !e.target.closest('button')) return;
  if (e.target.closest('.pin')) revealPane('pdf',viewer);
  choose(i);
});
document.querySelectorAll('[data-jump]').forEach(button => button.onclick = event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const id = button.dataset.jump;
  if (['intro', 'compare', 'code'].includes(id)) {
    const to = pane.querySelector({intro:'.foreword',compare:'.afterword',code:'.implementation'}[id]);
    if (id === 'intro') {
      choose(route[0],false);
      try { localStorage.removeItem(key+'.cursor'); } catch {}
      rememberURL(location.pathname+location.search);
    }
    to.tabIndex = -1;
    to.focus({preventScroll:true});
    scrollNotes(to.offsetTop);
    return;
  }
  const i = Number(id);
  choose(i);
  notes[i].querySelector('.pin').focus({preventScroll:true});
  if (button.matches('a')) revealPane('pdf',viewer);
  if (button.hasAttribute('data-example') && notes[i].querySelector('.worked')) {
    scrollNotes(notes[i].querySelector('.worked').offsetTop - 10);
  }
});
$('note-back').onclick = () => choose(navigation[$('note-num').selectedIndex-1]);
$('note-next').onclick = () => choose(navigation[$('note-num').selectedIndex+1]);
$('note-num').onchange = e => choose(Number(e.target.value));
function browse(p) {
  const target = Math.max(1, Math.min(count, Math.round(Number(p)) || page));
  const first = byPage.get(target)?.find(i => !notes[i].hidden);
  if (first === undefined) turn(target);
  else choose(first);
}
$('marks').onclick = e => {
  const b = e.currentTarget;
  b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');
  refreshMarks();
};
try {
  keyOnly = !bilingual && localStorage.getItem(key+'.keyOnly') === 'true';
  const cursor = localStorage.getItem(key+'.cursor');
  if (cursor !== null) start = indexOf(Number(cursor)+1);
} catch {}
if (location.hash.startsWith('#note-')) start = indexOf(location.hash.slice(6));
setRoute(keyOnly && (!notes[start] || keyNotes.includes(start)));
if (notes[start]) choose(start);
else choose(route[0],false);
// The interactive worked example and web fonts can shift a deep link after
// the initial layout. Do not pull a reader back once they have scrolled.
if (pane.scrollTop) {
  const initial = pane.scrollTop, target = current;
  window.addEventListener('load',async () => {
    await document.fonts.ready;
    if (current === target && pane.scrollTop === initial)
      alignReading(target);
  },{once:true});
}
window.addEventListener('hashchange', () => {
  if (!location.hash.startsWith('#note-')) return;
  choose(indexOf(location.hash.slice(6)));
});
let editing;
$('memo-open').onclick = () => {
  editing = current;
  $('memo-title').textContent = '批注 '+(current+1)+' · '+notes[current].querySelector('h2').textContent;
  $('memo-body').value = memo[pinOf(current)-1]?.text || '';
  $('saved').textContent = '笔记按批注保存，仅保留在当前浏览器。';
  $('memo').showModal();
};
$('memo-body').oninput = e => {
  memo[pinOf(editing)-1] = {page:pageOf(editing),note:editing+1,id:pinOf(editing),heading:notes[editing].querySelector('h2').textContent,text:e.target.value};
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
