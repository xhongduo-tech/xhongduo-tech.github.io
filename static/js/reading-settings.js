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

  // 更改排版后，将可见的第一段保留在原来的位置。论文旁注有独立的滚动区域。
  function resizeText() {
    const pane = document.querySelector('.annotation-scroll');
    const content = pane || document.querySelector('.article .prose');
    const top = pane ? pane.getBoundingClientRect().top : document.querySelector('.topbar').getBoundingClientRect().bottom;
    const block = content && [...content.querySelectorAll('p,li,h2,h3,pre,figure,table')].find(el => {
      const box = el.getBoundingClientRect();
      return box.bottom > top && box.top < window.innerHeight;
    });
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
  document.getElementById('open-reading')?.addEventListener('click', openOptions);
  apply();
  return api;
})();
