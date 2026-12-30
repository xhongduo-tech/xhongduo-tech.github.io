// Moving controls between the bar and the compact menu keeps selection,
// listeners and keyboard order in sync, including on rotation.
const bar = document.getElementById('paper-bar');
const handle = document.getElementById('paper-handle');
const more = document.getElementById('paper-more');
const menu = document.getElementById('paper-menu');
const compact = matchMedia('(max-width:900px), (max-width:1024px) and (pointer:coarse)');
const narrow = matchMedia('(max-width:660px)');
const pages = bar.querySelector('.page-tools');
const notes = bar.querySelector('.note-tools');
const controls = bar.querySelector('.paper-controls');
const extra = document.getElementById('compact-tools');
const heading = bar.querySelector('h1');
heading.title = heading.textContent;
let timer;
function setMenu(open) {
  menu.hidden = !open;
  more.setAttribute('aria-expanded',String(open));
}
function resize() {
  if (narrow.matches) extra.append(pages);
  else controls.before(pages);
  if (compact.matches) extra.append(notes);
  else controls.before(notes);
}
resize();
compact.addEventListener('change',resize);
narrow.addEventListener('change',resize);
function show() {
  clearTimeout(timer);
  bar.classList.add('shown');
  handle.setAttribute('aria-expanded','true');
}
function hide() {
  clearTimeout(timer);
  setMenu(false);
  bar.classList.remove('shown');
  handle.setAttribute('aria-expanded','false');
}
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (!menu.hidden || bar.matches(':hover') || bar.querySelector(':focus-visible')) return;
    hide();
  },450);
}
handle.onclick = () => {
  show();
  if (handle.matches(':focus-visible')) bar.querySelector('a').focus({preventScroll:true});
};
more.onclick = () => { show(); setMenu(menu.hidden); };
bar.addEventListener('focusin',show);
bar.addEventListener('click', event => {
  if (event.target.closest('.wordvec [data-pane],#wv-start') && !event.target.matches(':focus-visible')) hide();
  if (event.target.closest('#write-memo,#find-note,#memo-open,[data-blur]')) hide();
});
bar.addEventListener('focusout',schedule);
bar.addEventListener('pointerenter',show);
bar.addEventListener('pointerleave',schedule);
document.addEventListener('pointermove', event => {
  if (event.pointerType === 'mouse' && event.clientY <= 14 && !bar.classList.contains('shown')) {
    show();
    schedule();
  }
},{passive:true});
document.addEventListener('pointerdown',event => {
  if (handle.contains(event.target)) return;
  if (!bar.contains(event.target)) hide();
  else if (!menu.contains(event.target) && !more.contains(event.target)) setMenu(false);
});
document.addEventListener('keydown',event => {
  if (event.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  if (!menu.hidden) {
    setMenu(false);
    more.focus({preventScroll:true});
  } else {
    if (bar.contains(document.activeElement)) handle.focus({preventScroll:true});
    hide();
  }
});
document.querySelector('.panes').addEventListener('scroll',event => {
  // The synchronized pane may still be moving after the visible one stops.
  if (event.target.closest('[data-view=notes] .original,[data-view=pdf] .margins')) return;
  if (menu.hidden && !bar.matches(':hover') && !bar.querySelector(':focus-visible')) hide();
},{capture:true,passive:true});
