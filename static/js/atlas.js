// 中文输入法确认候选前保留当前结果。连续键入时只在停顿或离开输入框时更新历史。
function bindAtlasFilter(field, filter, remember) {
  let composing = false, timer;
  field.enterKeyHint = 'search';
  field.autocapitalize = 'none';
  field.setAttribute('autocorrect','off');
  function flush() {
    if (!timer) return;
    clearTimeout(timer);
    timer = null;
    remember();
  }
  function apply() {
    filter();
    if (remember) {
      clearTimeout(timer);
      timer = setTimeout(flush,350);
    }
  }
  field.addEventListener('compositionstart', () => { composing = true; });
  field.addEventListener('compositionend', () => { composing = false; apply(); });
  field.addEventListener('input', e => {
    if (!composing && !e.isComposing) apply();
  });
  field.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !composing && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      field.blur();
    }
  });
  field.addEventListener('blur',flush);
}

// Section links also work without JavaScript and preserve inbound anchors.
(() => {
  const nav = document.querySelector('.atlas-nav');
  const links = [...nav.querySelectorAll('a')];
  const panels = links.map(a => document.getElementById(a.hash.slice(1)));
  function display() {
    const target = document.getElementById(location.hash.slice(1));
    const current = target?.closest('.atlas-view') || panels[0];
    panels.forEach((panel, i) => {
      panel.hidden = panel !== current;
      if (panel === current) links[i].setAttribute('aria-current', 'location');
      else links[i].removeAttribute('aria-current');
    });
  }
  nav.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (link.hash !== location.hash) history.pushState(null, '', link.hash);
    display();
    if (nav.getBoundingClientRect().top < 0) nav.scrollIntoView();
  });
  window.addEventListener('hashchange', display);
  window.addEventListener('popstate', display);
  display();
})();
