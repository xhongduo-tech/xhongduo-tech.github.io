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
  display();
})();
