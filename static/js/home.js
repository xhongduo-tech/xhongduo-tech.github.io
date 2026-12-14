(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const filter = $('#entry-filter');
  filter.hidden = false;
  filter.addEventListener('click', e => {
    const button = e.target.closest('button');
    if (!button) return;
    $$('button', filter).forEach(b => b.setAttribute('aria-pressed', b === button));
    $$('.entry').forEach(a => {
      a.hidden = button.textContent !== '全部' && a.dataset.kind !== button.textContent;
    });
  });
})();
