/* 书页、论文旁注和工程长文共用排版偏好。全屏阅读器另行处理翻页和练习。 */
const xhdReading = (() => {
  'use strict';
  const root = document.documentElement;
  const options = document.getElementById('reading-options');
  const get = key => { try { return localStorage.getItem('xhd.reader.' + key); } catch { return null; } };
  const save = (key, value) => { try { localStorage.setItem(key, value); } catch { /* 仍在本页生效 */ } };
  const scales = [0.85, 0.95, 1, 1.1, 1.2, 1.35, 1.5];
  const style = {
    scale: scales.includes(+get('scale')) ? +get('scale') : 1,
    font: get('font') === 'sans' ? 'sans' : 'serif',
    leading: ['1.65','2.15'].includes(get('leading')) ? get('leading') : '1.9',
    exercises: get('exercises') === 'inline' ? 'inline' : 'folded',
    warm: get('warm') === 'true'
  };
  function apply() {
    root.dataset.bookFont = style.font;
    root.dataset.warm = style.warm;
    root.style.setProperty('--book-scale', style.scale);
    root.style.setProperty('--book-leading', style.leading);
    const tone = root.dataset.theme === 'dark' ? 'dark' : style.warm ? 'warm' : 'light';
    options.querySelector('output').value = Math.round(style.scale * 100) + '%';
    for (const b of options.querySelectorAll('[data-key]'))
      b.setAttribute('aria-pressed', b.value === (b.dataset.key === 'tone' ? tone : style[b.dataset.key]));
    for (const b of options.querySelectorAll('[data-size]'))
      b.disabled = !scales[scales.indexOf(style.scale) + Number(b.dataset.size)];
  }

  // 段首已在屏幕上方时，记住第一行完整可读的文字，避免按长段落的起点恢复。
  function visibleAnchor(content, top) {
    const block = [...content.querySelectorAll('p,li,h2,h3,pre,figure,table')].find(el => {
      const box = el.getBoundingClientRect();
      return box.bottom > top + 32 && box.top < window.innerHeight;
    });
    if (!block || block.getBoundingClientRect().top >= top || !block.matches('p,li,pre')) return block;
    const text = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let node; (node = text.nextNode());) {
      if (!node.data.trim() || node.parentElement.closest('.katex,button')) continue;
      range.selectNodeContents(node);
      if (range.getBoundingClientRect().bottom <= top) continue;
      let lo = 0, hi = node.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        range.setStart(node, mid);
        range.setEnd(node, mid + 1);
        if (range.getBoundingClientRect().top < top) lo = mid + 1;
        else hi = mid;
      }
      if (lo === node.length) continue;
      range.setStart(node, lo);
      range.setEnd(node, lo + 1);
      if (range.getBoundingClientRect().height) return range;
    }
    return block;
  }

  // 论文旁注有独立的滚动区域。
  function resizeText() {
    const pane = document.querySelector('.annotation-scroll');
    const content = pane || document.querySelector('.article .prose');
    const bar = document.querySelector('.rs-strip.pinned') || document.querySelector('.topbar');
    const top = pane ? pane.getBoundingClientRect().top : bar.getBoundingClientRect().bottom;
    const block = content && visibleAnchor(content, top);
    const y = block?.getBoundingClientRect().top;
    apply();
    if (block && (pane ? pane.scrollTop : window.scrollY) > 0)
      (pane || window).scrollBy({top:block.getBoundingClientRect().top - y, behavior:'instant'});
  }
  function setScale(delta) {
    const scale = scales[scales.indexOf(style.scale) + delta];
    if (!scale) return;
    style.scale = scale;
    save('xhd.reader.scale', scale);
    api.onChange();
  }
  function openOptions() {
    (document.fullscreenElement || document.body).append(options);
    apply();
    options.showModal();
  }
  const api = {style, apply, setScale, openOptions, onChange:resizeText};
  options.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.size) return setScale(+b.dataset.size);
    if (b.hasAttribute('data-default')) {
      Object.assign(style, {scale:1, font:'serif', leading:'1.9'});
      for (const key of ['scale','font','leading']) save('xhd.reader.' + key, style[key]);
      if (options.querySelector('[data-key=exercises]')) {
        style.exercises = 'folded';
        save('xhd.reader.exercises', style.exercises);
      }
    } else if (b.dataset.key === 'tone') {
      style.warm = b.value === 'warm';
      root.dataset.theme = b.value === 'dark' ? 'dark' : 'light';
      save('xhd.theme', root.dataset.theme);
      save('xhd.reader.warm', style.warm);
    } else if (b.dataset.key) {
      style[b.dataset.key] = b.value;
      save('xhd.reader.' + b.dataset.key, b.value);
    } else return;
    api.onChange();
  });
  for (const dialog of document.querySelectorAll('.reading-dialog')) dialog.addEventListener('click', e => {
    if (e.target.closest('[data-dismiss],a')) dialog.close();
    if (e.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) dialog.close();
  });
  for (const button of document.querySelectorAll('#open-reading, [data-open-reading]'))
    button.addEventListener('click', openOptions);
  apply();
  return api;
})();

// In the embedded reader the enclosing page owns native fullscreen.
(() => {
  const button = document.getElementById('paper-fullscreen');
  if (!button) return;
  const frame = window.frameElement;
  const root = frame?.id === 'paper-frame' ? frame.parentElement : document.documentElement;
  const owner = root.ownerDocument;
  if (!owner.fullscreenEnabled) return;
  function update() {
    const active = Boolean(owner.fullscreenElement);
    button.title = active ? '退出全屏' : '进入全屏';
    button.setAttribute('aria-label',button.title);
    button.setAttribute('aria-pressed',String(active));
  }
  // A catalog click already requests fullscreen on the containing stage.
  // A standalone deep link needs a fresh gesture; never re-enter after Escape.
  if (!frame && document.querySelector('.wordvec') && !owner.fullscreenElement) {
    const modes = document.querySelector('.paper-views');
    const enter = event => {
      if (!event.target.closest('button')) return;
      disarm();
      if (!owner.fullscreenElement) root.requestFullscreen({navigationUI:'hide'}).catch(() => {});
    };
    function disarm() {
      modes.removeEventListener('click',enter);
      owner.removeEventListener('fullscreenchange',disarm);
    }
    modes.addEventListener('click',enter);
    owner.addEventListener('fullscreenchange',disarm);
    button.addEventListener('click',disarm,{once:true});
  }
  button.hidden = false;
  button.onclick = async () => {
    try {
      if (owner.fullscreenElement) await owner.exitFullscreen();
      else await root.requestFullscreen();
    } catch { /* The viewport remains available. */ }
  };
  owner.addEventListener('fullscreenchange',update);
  window.addEventListener('pagehide',() => owner.removeEventListener('fullscreenchange',update),{once:true});
  update();
})();
