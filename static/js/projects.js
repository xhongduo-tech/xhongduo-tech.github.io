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
  input.addEventListener('input', filter);
  window.addEventListener('pageshow', () => {
    filter();
    let read = {};
    try { read = JSON.parse(localStorage.getItem('xhd.rs.v1')) || {}; } catch {}
    for (const a of document.querySelectorAll('[data-read-id]')) {
      a.classList.toggle('read', !!read[a.dataset.readId]);
    }
  });
})();
