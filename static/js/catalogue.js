/* 目录保留原有锚点，筛选时直接在书页上显示匹配的章和正文。 */
(() => {
  const $ = s => document.querySelector(s);
  const query = $('#toc-search'), part = $('#toc-part'), written = $('#written-only');
  const spread = $('.spread'), result = $('.toc-result');
  const parts = [...spread.querySelectorAll('.toc-part')];
  $('.book-controls').hidden = false;
  function apply() {
    const terms = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const only = written.getAttribute('aria-pressed') === 'true';
    const active = Boolean(terms.length || only || part.value);
    let count = 0;
    for (const group of parts) {
      let matches = 0;
      const selected = !part.value || part.value === group.id;
      for (const row of group.querySelectorAll('[data-chapter]')) {
        const name = row.dataset.name.toLowerCase();
        const inChapter = terms.every(t => name.includes(t));
        let sections = 0;
        for (const link of row.querySelectorAll('.written-link')) {
          const title = link.textContent.toLowerCase();
          link.hidden = !terms.every(t => name.includes(t) || title.includes(t));
          if (!link.hidden) sections++;
        }
        row.hidden = !selected || (!sections && (only || !inChapter));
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
    written.setAttribute('aria-pressed', 'false');
    apply();
  }
  query.addEventListener('input', apply);
  part.addEventListener('change', apply);
  written.addEventListener('click', () => {
    written.setAttribute('aria-pressed', written.getAttribute('aria-pressed') !== 'true');
    apply();
  });
  result.querySelector('button').addEventListener('click', () => { reset(); query.focus(); });
  window.addEventListener('hashchange', () => {
    const target = parts.find(p => '#' + p.id === location.hash);
    if (target) { reset(); target.scrollIntoView(); }
  });
  apply();
})();
