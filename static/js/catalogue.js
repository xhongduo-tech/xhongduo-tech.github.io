/* 目录保留原有锚点，筛选时直接在书页上显示匹配的章和正文。 */
(() => {
  const $ = s => document.querySelector(s);
  const query = $('#toc-search'), part = $('#toc-part'), toggle = $('#written-only');
  const spread = $('.spread'), result = $('.toc-result');
  const parts = [...spread.querySelectorAll('.toc-part')];
  $('.book-controls').hidden = false;
  const tabs = [...document.querySelectorAll('.volumes a')];
  function apply() {
    const volume = tabs.find(a => a.hash === location.hash)?.dataset.volume;
    tabs.forEach(a => {
      if (a.dataset.volume === volume) a.setAttribute('aria-current', 'true');
      else a.removeAttribute('aria-current');
    });
    document.querySelectorAll('[data-info]').forEach(el => el.hidden = el.dataset.info !== volume);
    for (const option of part.options) {
      option.hidden = Boolean(volume && option.value && document.getElementById(option.value).dataset.volume !== volume);
    }
    if (part.selectedOptions[0]?.hidden) part.value = '';
    const terms = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const expanded = toggle.getAttribute('aria-pressed') === 'true';
    const active = Boolean(volume || terms.length || part.value);
    toggle.textContent = expanded ? '收起小节' : '展开小节';
    let count = 0;
    for (const group of parts) {
      let matches = 0;
      const selected = (!volume || volume === group.dataset.volume) && (!part.value || part.value === group.id);
      for (const row of group.querySelectorAll('[data-chapter]')) {
        const name = row.dataset.name.toLowerCase();
        const inChapter = terms.every(t => name.includes(t));
        let sections = 0;
        for (const link of row.querySelectorAll('.written-link')) {
          const title = link.textContent.toLowerCase();
          const matchesTitle = terms.every(t => name.includes(t) || title.includes(t));
          link.hidden = !matchesTitle || (!expanded && inChapter);
          if (!link.hidden) sections++;
        }
        row.hidden = !selected || (!sections && !inChapter);
        if (!row.hidden) matches++;
      }
      group.hidden = matches === 0;
      count += matches;
    }
    result.hidden = !active;
    result.querySelector('span').textContent = count ? '找到 ' + count + ' 章' : '没有符合条件的章节，试试其他关键词。';
    spread.hidden = count === 0;
    spread.classList.toggle('single', count < 10);
  }
  function reset() {
    query.value = part.value = '';
    toggle.setAttribute('aria-pressed', 'false');
    apply();
  }
  query.addEventListener('input', apply);
  part.addEventListener('change', apply);
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-pressed', toggle.getAttribute('aria-pressed') !== 'true');
    apply();
  });
  result.querySelector('button').addEventListener('click', () => {
    history.replaceState(null, '', '#toc');
    reset();
    query.focus();
  });
  function navigate() {
    reset();
    const target = parts.find(p => '#' + p.id === location.hash);
    if (target) target.scrollIntoView();
    else if (tabs.some(a => a.hash === location.hash) || location.hash === '#toc') $('#toc').scrollIntoView();
  }
  tabs.forEach(a => a.addEventListener('click', e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    history.pushState(null, '', a.hash === location.hash ? '#toc' : a.hash);
    navigate();
  }));
  window.addEventListener('hashchange', navigate);
  // Keep native volume anchors for readers without JavaScript.
  document.querySelectorAll('.spread .volume-head').forEach(h => h.removeAttribute('id'));
  navigate();
})();
