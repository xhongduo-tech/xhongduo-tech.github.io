// Refresh completion markers when returning from an experiment.
(() => {
  const cards = document.querySelectorAll('[data-experiment]');
  function refresh() {
    for (const card of cards) {
      let done = false;
      try { done = localStorage.getItem('xhd.lab.' + card.dataset.experiment) === 'done'; } catch {}
      card.classList.toggle('complete', done);
    }
  }
  addEventListener('pageshow', refresh);
  addEventListener('storage', event => {
    if (!event.key || event.key.startsWith('xhd.lab.')) refresh();
  });
})();
