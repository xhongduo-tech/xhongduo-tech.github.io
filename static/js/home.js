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

(() => {
  const filter = document.getElementById('series-filter');
  const buttons = [...filter.querySelectorAll('button')];
  function select(active) {
    for (const button of buttons) {
      document.getElementById(button.getAttribute('aria-controls')).hidden = active !== button;
      button.setAttribute('aria-pressed', button === active);
    }
    history.replaceState({...history.state,series:buttons.indexOf(active)},'');
  }
  filter.hidden = false;
  for (const button of buttons) button.onclick = () => select(button);
  select(buttons[history.state?.series] || buttons[0]);
})();
