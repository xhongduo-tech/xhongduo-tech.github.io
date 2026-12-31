// Keep ordinary anchors for volumes, parts and sections. History state belongs
// to this visit, so a shared /book/ link always opens the shelf.
(() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => [...root.querySelectorAll(selector)];
  const query = $('#toc-search'), part = $('#toc-part'), toggle = $('#written-only');
  const result = $('.index-count'), clear = $('button', result);
  const tabs = all('.volume-list a[data-volume]');
  const groups = all('.book-part').map(node => ({
    node, volume: node.closest('[data-vol]'),
    rows: all('li[data-chapter]', node).map(row => ({
      row, name: row.dataset.name.toLowerCase(), button: $('button', row),
      list: $('.index-sections', row), sections: all('.written-link', row)
    }))
  }));
  const rows = groups.flatMap(g => g.rows);
  for (const {button} of rows) button.hidden = false;
  $('.index-controls').hidden = result.hidden = false;
  let selected = '', expanded = false, overrides = {};
  function remember() {
    history.replaceState({ ...history.state, catalogue: {
      selected, expanded, overrides, query: query.value, part: part.value
    }}, '');
  }
  function apply() {
    const terms = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    for (const tab of tabs) {
      if (tab.dataset.volume === selected) tab.setAttribute('aria-current','true');
      else tab.removeAttribute('aria-current');
    }
    for (const option of part.options) {
      option.hidden = !!(selected && option.value &&
        document.getElementById(option.value).closest('[data-vol]').dataset.vol !== selected);
    }
    if (part.selectedOptions[0]?.hidden) part.value = '';
    toggle.textContent = expanded ? '收起小节' : '展开小节';
    toggle.setAttribute('aria-pressed', expanded);
    let count = 0, total = 0;
    all('.book-volume').forEach(v => v.hidden = true);
    for (const {node,volume,rows} of groups) {
      let found = 0;
      if ((!selected || selected === volume.dataset.vol) && (!part.value || part.value === node.id)) {
        for (const {row,name,button,list,sections} of rows) {
          const chapter = terms.every(t => name.includes(t));
          let hits = 0;
          for (const a of sections) {
            a.hidden = !terms.every(t => name.includes(t) || a.dataset.title.toLowerCase().includes(t));
            if (!a.hidden) hits++;
          }
          row.hidden = !chapter && !hits;
          if (row.hidden) continue;
          const open = overrides[row.dataset.chapter] ?? (expanded || !chapter);
          list.hidden = !open;
          button.setAttribute('aria-expanded', open);
          found++;
          total += hits;
        }
      }
      node.hidden = !found;
      if (found) volume.hidden = false;
      $('h3 small',node).textContent = found+' 章';
      count += found;
    }
    $('span', result).textContent = count ? '共 '+count+' 章　·　'+total+' 节' : '没有匹配的章节，试试其他关键词。';
    clear.hidden = !part.value && !query.value;
  }
  function update() { overrides = {}; apply(); remember(); }
  for (const {row,button,list} of rows) button.onclick = () => {
    const open = list.hidden;
    overrides[row.dataset.chapter] = open;
    list.hidden = !open;
    button.setAttribute('aria-expanded',open);
    remember();
  };
  bindAtlasFilter(query, () => { overrides = {}; apply(); }, remember);
  part.onchange = update;
  toggle.onclick = () => { expanded = !expanded; update(); };
  function select(volume, reset) {
    const hash = volume ? '#vol-'+volume : '#toc';
    if (hash !== location.hash) history.pushState(null, '', hash);
    selected = volume;
    part.value = '';
    if (reset) { query.value = ''; expanded = false; }
    update();
    if ($('#toc').getBoundingClientRect().top < 0) $('#toc').scrollIntoView();
  }
  for (const tab of tabs) tab.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    event.preventDefault();
    select(tab.dataset.volume, false);
  };
  clear.onclick = () => { select(selected,true); query.focus({ preventScroll:true }); };
  function restore() {
    const state = history.state?.catalogue;
    const hash = location.hash;
    const target = groups.find(g => '#'+g.node.id === hash);
    const fromHash = tabs.find(a => a.hash === hash)?.dataset.volume;
    selected = state?.selected ?? fromHash ?? target?.volume.dataset.vol ?? '';
    query.value = state?.query || '';
    part.value = state?.part || '';
    expanded = state?.expanded || false;
    overrides = state?.overrides || {};
    apply();
    if (!state && target) target.node.scrollIntoView({behavior:'instant'});
    else if (!state && (fromHash != null || hash === '#shelf')) window.scrollTo({top:0,behavior:'instant'});
  }
  window.addEventListener('hashchange', restore);
  restore();
})();
