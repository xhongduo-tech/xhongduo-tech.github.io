/* 做项目：毕业项目状态（未开始/进行中/已完成）与章末实验打勾，保存在 localStorage */
(() => {
  'use strict';
  const KEY = 'xhd.proj.v1';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  let st = {}; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* ignore */ }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch { /* 本次访问内保留状态 */ } };
  const LABEL = { todo: '未开始', doing: '进行中', done: '已完成' }, NEXT = { todo: 'doing', doing: 'done', done: 'todo' };

  function paint() {
    $$('[data-cap]').forEach(li => {
      const s = st['cap:' + li.dataset.cap] || 'todo', b = $('[data-status-btn]', li);
      b.className = 'status s-' + s; b.textContent = LABEL[s];
    });
    $('#cap-count').textContent = $$('[data-cap]').filter(li => st['cap:' + li.dataset.cap] === 'done').length;
    const boxes = $$('input[data-lab]');
    boxes.forEach(b => { b.checked = st['lab:' + b.dataset.lab] === 'done'; });
    $('#lab-count').textContent = boxes.filter(b => b.checked).length;
  }
  $$('[data-status-btn]').forEach(b => b.addEventListener('click', () => {
    const k = 'cap:' + b.closest('[data-cap]').dataset.cap, cur = st[k] || 'todo', nx = NEXT[cur];
    nx === 'todo' ? delete st[k] : (st[k] = nx); save(); paint();
  }));
  $$('input[data-lab]').forEach(b => b.addEventListener('change', () => {
    const k = 'lab:' + b.dataset.lab; b.checked ? (st[k] = 'done') : delete st[k]; save(); paint();
  }));
  paint();
})();

// Search all chapters across topics. Keep the reader's expanded groups on reset.
(() => {
  const input = document.querySelector('#topic-q');
  const groups = [...document.querySelectorAll('.topic-index')];
  const cards = document.querySelector('.topic-grid');
  let beforeSearch;
  function filter() {
    const terms = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (terms.length && !beforeSearch) beforeSearch = groups.map(group => group.open);
    let results = 0;
    cards.hidden = !!terms.length;
    groups.forEach((group, i) => {
      let count = 0;
      for (const section of group.querySelectorAll('section')) {
        let visible = 0;
        for (const row of section.querySelectorAll('[data-terms]')) {
          row.hidden = !terms.every(term => row.dataset.terms.toLowerCase().includes(term));
          if (!row.hidden) visible++;
        }
        section.hidden = !visible;
        count += visible;
      }
      group.hidden = !count;
      group.open = terms.length ? !!count : beforeSearch?.[i] ?? group.open;
      group.querySelector('summary small').textContent = count + ' 篇';
      results += count;
    });
    if (!terms.length) beforeSearch = null;
    document.getElementById('topic-result').textContent = results ? '共 ' + results + ' 篇' : '没有匹配的内容，试试其他关键词';
  }
  bindAtlasFilter(input, filter);
  window.addEventListener('pageshow', () => {
    filter();
    let read = {};
    try { read = JSON.parse(localStorage.getItem('xhd.rs.v1')) || {}; } catch {}
    for (const a of document.querySelectorAll('[data-read-id]')) {
      a.classList.toggle('read', !!read[a.dataset.readId]);
    }
  });
})();

// Direct links from the book open the right assignment, even inside closed groups.
(() => {
  const query = document.querySelector('#lab-q'), pending = document.querySelector('#todo-only');
  const groups = [...document.querySelectorAll('.labgroup')];
  let previous;
  function filter() {
    const words = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const active = words.length || pending.checked;
    if (active && !previous) previous = groups.map(g => g.open);
    let hits = 0;
    for (const [i,group] of groups.entries()) {
      const heading = group.querySelector('summary').textContent;
      let found = 0;
      for (const item of group.querySelectorAll('li[id]')) {
        const haystack = (heading+' '+item.textContent).toLowerCase();
        item.hidden = (pending.checked && item.querySelector('input').checked) || !words.every(w=>haystack.includes(w));
        if (!item.hidden) found++;
      }
      group.hidden = !found;
      group.open = active ? !!found : previous?.[i] ?? group.open;
      hits += found;
    }
    if (!active) previous = null;
    document.querySelector('#lab-result').textContent = active ? '符合条件的实验 ' + hits + ' 个' : '';
  }
  function reveal() {
    if (!location.hash.startsWith('#lab-')) return;
    const item = document.getElementById(location.hash.slice(1));
    const section = item?.closest('.labgroup');
    if (!section) return;
    query.value = ''; pending.checked = false; filter();
    section.open = true;
    requestAnimationFrame(()=>item.scrollIntoView({block:'center',behavior:'instant'}));
  }
  bindAtlasFilter(query, filter);
  pending.onchange = filter;
  document.querySelector('.lab-filter').hidden = false;
  document.querySelector('#labs').addEventListener('change', e => {
    if (e.target.matches('[data-lab]') && pending.checked) filter();
  });
  addEventListener('hashchange',reveal);
  addEventListener('pageshow',()=>{ filter(); reveal(); });
})();

// Keep the experiment list usable without JS. Back from a lab restores the
// filters for this history entry and re-reads completion from this browser.
(() => {
  const input = document.querySelector('#bench-q'), track = document.querySelector('#bench-track');
  const pending = document.querySelector('#bench-todo'), empty = document.querySelector('#bench-empty');
  const cards = [...document.querySelectorAll('[data-experiment]')].map(card => ({
    card, text: (card.dataset.keywords+' '+card.textContent).toLowerCase()
  }));
  function apply() {
    const terms = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let found = 0, done = 0;
    for (const {card,text} of cards) {
      const complete = card.classList.contains('complete');
      if (complete) done++;
      card.hidden = (pending.checked && complete) || (track.value && track.value !== card.dataset.track)
        || !terms.every(term=>text.includes(term));
      if (!card.hidden) found++;
    }
    empty.hidden = found > 0;
    const total = done+' / '+cards.length+' 已完成';
    document.querySelector('#bench-count').textContent =
      found === cards.length ? total : '找到 '+found+' 个 · '+total;
  }
  function remember() {
    if (location.hash !== '#mine') return;
    const experiments = {query:input.value, track:track.value, pending:pending.checked};
    try { history.replaceState({...history.state, experiments}, ''); } catch {}
  }
  function refresh() {
    for (const {card} of cards) {
      let on = false;
      try { on = localStorage.getItem('xhd.lab.' + card.dataset.experiment) === 'done'; } catch {}
      card.classList.toggle('complete',on);
    }
    apply();
  }
  const saved = history.state?.experiments;
  if (saved) {
    input.value = saved.query;
    track.value = saved.track;
    pending.checked = saved.pending;
  }
  bindAtlasFilter(input, apply, remember);
  track.onchange = pending.onchange = () => { apply(); remember(); };
  empty.querySelector('button').onclick = () => {
    input.value = track.value = '';
    pending.checked = false;
    apply(); remember();
    input.focus();
  };
  document.querySelector('.bench-filter').hidden = false;
  refresh();
  addEventListener('pageshow', refresh);
  addEventListener('pagehide', remember);
  addEventListener('storage', event => {
    if (!event.key || event.key.startsWith('xhd.lab.')) refresh();
  });
})();
