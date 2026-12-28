(() => {
  'use strict';

  // Keep the selected topic and category when returning from an article.
  function setupFilter(id, key, update) {
    const group = document.getElementById(id);
    const buttons = [...group.querySelectorAll('button')];
    if (!buttons.length) return;
    function select(active) {
      for (const button of buttons) button.setAttribute('aria-pressed', button === active);
      update(active);
    }
    group.hidden = false;
    select(buttons[history.state?.[key]] || buttons[0]);
    buttons.forEach((button, index) => button.addEventListener('click', () => {
      select(button);
      history.replaceState({ ...history.state, [key]: index }, '');
    }));
  }

  setupFilter('entry-filter', 'category', active => {
    for (const entry of document.querySelectorAll('#entries .entry')) {
      entry.hidden = active.textContent !== '全部' && active.textContent !== entry.dataset.kind;
    }
  });
  setupFilter('series-filter', 'series', active => {
    for (const series of document.querySelectorAll('#routes .series')) {
      series.hidden = active.getAttribute('aria-controls') !== series.id;
    }
  });
})();
