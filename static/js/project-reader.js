// Use the same outline on large screens and in the compact reader.
(() => {
  const root = document.querySelector('.layout[data-track]');
  const panel = root?.querySelector('#rs-drawer');
  if (!panel || !panel.showModal) return;
  const strip = root.querySelector('.rs-strip'), position = strip.querySelector('.rs-position');
  const toc = root.querySelector('#rs-toc'), rail = root.querySelector('.rail');
  const controls = strip.querySelectorAll('[data-panel]');
  const compact = matchMedia('(max-width:1180px)');
  const phone = matchMedia('(max-width:820px)');
  const label = root.querySelector('h1').textContent.trim();
  function center(list, current) {
    if (current) list.scrollTop += current.getBoundingClientRect().top - list.getBoundingClientRect().top - list.clientHeight * .35;
  }
  function locate() {
    if (toc && !phone.matches) center(toc, toc.querySelector('[aria-current]'));
    if (panel.open) panel.close();
  }
  if (toc) {
    const form = toc.querySelector('.rs-find'), field = form.querySelector('input');
    const groups = [...toc.querySelectorAll('details')];
    let saved;
    field.oninput = () => {
      const words = field.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
      if (!saved) saved = new Set(groups.filter(d => d.open));
      let count = 0;
      for (const group of groups) {
        const groupName = group.querySelector('summary').textContent;
        let hits = 0;
        for (const li of group.querySelectorAll('li')) {
          const title = (groupName + ' ' + li.textContent).toLowerCase();
          li.hidden = !words.every(word => title.includes(word));
          if (!li.hidden) hits++;
        }
        count += hits;
        group.hidden = !hits;
        group.open = words.length ? hits > 0 : saved.has(group);
      }
      if (!words.length) saved = null;
      form.querySelector('output').textContent = words.length ? count + ' 篇' : '';
      toc.scrollTop = 0;
    };
    form.hidden = false;
  }
  root.classList.add('rs-ready');
  locate();
  function refresh() {
    if (!compact.matches || panel.open) return;
    const stuck = strip.getBoundingClientRect().top <= 1;
    strip.classList.toggle('pinned', stuck);
    if (!stuck) return;
    const current = rail.querySelector('li:not([hidden]) a.active');
    const title = current ? current.textContent : label;
    if (position.textContent !== title) position.textContent = title;
  }
  position.onclick = event => { event.preventDefault(); window.scrollTo(0,0); };
  let restore;
  for (const button of controls) {
    button.setAttribute('aria-expanded','false');
    button.hidden = false;
    button.onclick = () => {
      const side = root.querySelector(':scope > .' + button.dataset.panel);
      const marker = document.createComment('outline');
      side.replaceWith(marker);
      panel.setAttribute('aria-label',side.getAttribute('aria-label'));
      panel.querySelector('strong').textContent = side.getAttribute('aria-label');
      panel.append(side);
      button.setAttribute('aria-expanded','true');
      restore = () => {
        marker.replaceWith(side);
        button.setAttribute('aria-expanded','false');
        refresh();
      };
      panel.showModal();
      const list = side.firstElementChild;
      const active = list.querySelector('[aria-current="page"],a.active');
      center(list, active?.getClientRects().length ? active : null);
    };
  }
  panel.onclose = () => restore?.();
  panel.onclick = event => {
    if (event.target.closest('button,a')) panel.close();
    else if (event.target === panel) {
      const rect = panel.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) panel.close();
    }
  };
  phone.addEventListener('change',locate);
  compact.addEventListener('change',locate);
  addEventListener('scroll',refresh,{passive:true});
  addEventListener('pageshow',refresh);
  new MutationObserver(refresh).observe(rail,{subtree:true,attributes:true,attributeFilter:['class','hidden']});
  refresh();
})();
