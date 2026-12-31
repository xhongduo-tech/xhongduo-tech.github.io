/* 全书实践：毕业项目状态（未开始/进行中/已完成）与章末实验打勾，保存在 localStorage */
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
    $$('input[data-lab]').forEach(b => { b.checked = st['lab:' + b.dataset.lab] === 'done'; });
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

// Direct links from the book open the right assignment, even inside closed groups.
(() => {
  function reveal() {
    if (location.hash === '#labs' || location.hash === '#capstones') {
      const target = document.getElementById(location.hash.slice(1));
      requestAnimationFrame(() => target.scrollIntoView({behavior:'instant'}));
      return;
    }
    if (!location.hash.startsWith('#lab-')) return;
    const item = document.getElementById(location.hash.slice(1));
    const section = item?.closest('.labgroup');
    if (!section) return;
    section.open = true;
    requestAnimationFrame(()=>item.scrollIntoView({block:'center',behavior:'instant'}));
  }
  addEventListener('hashchange', reveal);
  addEventListener('pageshow', reveal);
})();
