// Use the same outline on large screens and in the compact reader.
(() => {
  const root = document.querySelector('.layout[data-track]');
  const panel = root?.querySelector('#rs-drawer');
  if (!panel || !panel.showModal) return;
  const strip = root.querySelector('.rs-strip'), position = strip.querySelector('.rs-position');
  const toc = root.querySelector('#rs-toc'), rail = root.querySelector('.rail');
  const controls = strip.querySelectorAll('[data-panel]');
  const compact = matchMedia('(max-width:1180px)');
  const phone = matchMedia('(max-width:820px), (max-width:1180px) and (max-height:500px) and (pointer:coarse)');
  const label = root.querySelector('h1').textContent.trim();
  // On iOS the software keyboard shrinks the visual viewport, not necessarily the layout viewport.
  const view = window.visualViewport;
  function fitPanel() {
    if (!panel.open || !view || view.scale > 1.01) return;
    panel.style.setProperty('--rs-visible', Math.round(view.height)+'px');
    panel.style.setProperty('--rs-bottom', Math.max(0, innerHeight-view.height-view.offsetTop)+'px');
  }
  for (const field of root.querySelectorAll('input[type=search]')) {
    // Safari may send the candidate-selection Enter without isComposing.
    let committed = false;
    field.addEventListener('compositionstart', () => { field.dataset.composing = '1'; });
    field.addEventListener('compositionend', () => {
      delete field.dataset.composing;
      committed = true;
      setTimeout(() => { committed = false; }, 0);
      field.dispatchEvent(new Event('input', {bubbles:true}));
    });
    field.addEventListener('keydown', event => {
      if (field.dataset.composing || committed || event.isComposing || event.keyCode === 229) return;
      if (event.key === 'Enter') {
        event.preventDefault();
        field.blur();
      } else if (event.key === 'Escape' && field.value) {
        event.preventDefault();
        field.value = '';
        field.dispatchEvent(new Event('input', {bubbles:true}));
      }
    });
  }
  function center(list, current) {
    if (!current) return;
    const box = list.getBoundingClientRect(), item = current.getBoundingClientRect();
    const head = list.querySelector('.rs-find')?.offsetHeight || 0;
    if (item.top < box.top + head || item.bottom > box.bottom) {
      list.scrollTop += item.top - box.top - head - Math.max(0,(list.clientHeight - head - item.height) / 2);
    }
  }
  function locate() {
    if (toc && !phone.matches) center(toc, toc.querySelector('[aria-current]'));
    if (panel.open) panel.close();
  }
  if (toc) {
    const form = toc.querySelector('.rs-find'), field = form.querySelector('input');
    const groups = [...toc.querySelectorAll('details')];
    let saved, previous;
    field.oninput = event => {
      if (field.dataset.composing || event.isComposing || previous === field.value) return;
      previous = field.value;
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
    const stuck = strip.getBoundingClientRect().top <= (parseFloat(getComputedStyle(strip).top) || 0) + 1;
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
      if (panel.open) return;
      if (restore) releasePanel();
      const side = root.querySelector(':scope > .' + button.dataset.panel);
      if (!side) return;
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
      fitPanel();
      view?.addEventListener('resize',fitPanel);
      view?.addEventListener('scroll',fitPanel);
      const list = side.firstElementChild;
      const active = list.querySelector('[aria-current="page"],a.active');
      center(list, active?.getClientRects().length ? active : null);
    };
  }
  function releasePanel() {
    if (panel.open) return;
    resetDrag();
    view?.removeEventListener('resize',fitPanel);
    view?.removeEventListener('scroll',fitPanel);
    restore?.();
    restore = null;
  }
  panel.onclose = releasePanel;
  // Only the handle tracks the drag. Native scrolling, swipe-back and pinch remain available on the list.
  const head = panel.querySelector('.rs-drawer-head');
  let drag;
  head.onpointerdown = e => {
    if (!e.isPrimary || e.pointerType !== 'touch' || e.target.closest('button') || view?.scale > 1.01) return;
    if (e.clientX < 30 || e.clientX > innerWidth-30) return;
    drag = {id:e.pointerId,start:e.clientY,x:e.clientX};
  };
  head.onpointermove = e => {
    if (drag?.id !== e.pointerId) return;
    const down = e.clientY-drag.start, across = Math.abs(e.clientX-drag.x);
    if (!drag.vertical) {
      if (Math.max(Math.abs(down),across) < 8) return;
      if (down <= across) return resetDrag();
      drag.vertical = true;
    }
    panel.style.transform = 'translateY('+Math.max(0,down)+'px)';
  };
  head.onpointerup = e => {
    if (drag?.id !== e.pointerId) return;
    if (drag.vertical && e.clientY - drag.start > Math.min(90,panel.clientHeight * .23)) panel.close();
    resetDrag();
  };
  function resetDrag() {
    panel.style.removeProperty('transform');
    drag = null;
  }
  head.onpointercancel = head.onlostpointercapture = resetDrag;
  addEventListener('pagehide', () => {
    if (panel.open) panel.close();
    // The queued close event may not run before Safari freezes the document.
    if (restore) releasePanel();
  });
  panel.onclick = event => {
    if (event.target.closest('button,a')) panel.close();
    else if (event.target === panel) {
      const rect = panel.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) panel.close();
    }
  };
  phone.addEventListener('change',locate);
  compact.addEventListener('change',locate);
  let frame;
  function update() {
    if (!frame && compact.matches) frame = requestAnimationFrame(() => {
      frame = 0;
      refresh();
    });
  }
  addEventListener('scroll',update,{passive:true});
  addEventListener('pageshow',refresh);
  new MutationObserver(update).observe(rail,{subtree:true,attributes:true,attributeFilter:['class','hidden']});
  refresh();

  // Anchor the first visible paragraph, not the document's pixel offset. Sample only
  // after scrolling settles. Ignore keyboard / address bar height changes and zoom.
  const article = root.querySelector('article.prose');
  if (!article || !matchMedia('(pointer:coarse)').matches) return;
  let width = innerWidth, anchor, idle, rotation, correction;
  function remember() {
    if (rotation || correction || width !== innerWidth || panel.open || view?.scale > 1.01) return;
    anchor = null;
    if (!compact.matches || !strip.classList.contains('pinned') || document.querySelector('dialog[open]')) return;
    const top = strip.getBoundingClientRect().bottom;
    for (let y = top+24; y < Math.min(innerHeight, top+130); y += 24) {
      const block = document.elementFromPoint(innerWidth*.4,y)?.closest('p,li,pre,figure,h2,h3,tr,.math-display,.w-row,.bench-row,[data-bench]');
      if (!block || !article.contains(block)) continue;
      const box = block.getBoundingClientRect();
      anchor = {block, offset:box.top-top, height:box.height};
      break;
    }
  }
  function settled() {
    clearTimeout(idle);
    idle = setTimeout(remember, 90);
  }
  addEventListener('scroll', settled, {passive:true});
  addEventListener('pageshow', () => { width = innerWidth; settled(); });
  addEventListener('pagehide', () => {
    clearTimeout(idle);
    cancelAnimationFrame(rotation);
    clearTimeout(correction);
    rotation = correction = anchor = null;
  });
  function cancelCorrection() {
    if (!correction) return;
    clearTimeout(correction);
    correction = null;
    settled();
  }
  for (const type of ['pointerdown','touchstart','wheel','keydown']) {
    window.addEventListener(type,cancelCorrection,{passive:true});
  }
  function alignPassage() {
    if (!anchor || !compact.matches || view?.scale > 1.01 || document.querySelector('dialog[open]') ||
        !anchor.block.getClientRects().length) return;
    const box = anchor.block.getBoundingClientRect();
    const offset = anchor.offset < 0 && anchor.height ? anchor.offset * box.height / anchor.height : anchor.offset;
    const delta = box.top - strip.getBoundingClientRect().bottom - offset;
    if (Math.abs(delta) > 1) window.scrollBy({top:delta,behavior:'instant'});
  }
  addEventListener('resize', () => {
    if (width === innerWidth) return;
    width = innerWidth;
    cancelAnimationFrame(rotation);
    clearTimeout(correction);
    rotation = requestAnimationFrame(() => {
      rotation = null;
      refresh();
      alignPassage();
      // Earlier tables and math reflow in successive ResizeObserver passes.
      // Once they settle, correct only if the reader has not already moved.
      correction = setTimeout(() => {
        correction = null;
        alignPassage();
        settled();
      }, 150);
    });
  });
})();
