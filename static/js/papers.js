(() => {
  const $ = id => document.getElementById(id);
  const base = document.body.dataset.base;
  const guides = Array.from(document.querySelectorAll('.guide-list li'));
  for (const item of guides) {
    try {
      const key = 'xhd.paper.'+item.dataset.id+'.cursor';
      const label = item.querySelector('[data-count]');
      const saved = localStorage.getItem(key);
      const cursor = saved === null ? -1 : item.dataset.pins.split(',').indexOf(String(Number(saved)+1));
      if (cursor > 0 && cursor < Number(label.dataset.count)) {
        label.textContent = '上次读到 '+(cursor+1)+' / '+label.dataset.count+'　→';
      }
    } catch {}
  }
  function filter() {
    const query = $('guide-q').value.trim().toLowerCase();
    guides.forEach(item => {
      item.hidden = ['track','level'].some(k => $(k).value && $(k).value !== item.dataset[k])
        || !(item.textContent + ' ' + item.dataset.search).toLowerCase().includes(query);
    });
    const visible = guides.filter(g => !g.hidden);
    const core = visible.filter(g => g.dataset.level==='核心').length;
    $('guide-count').textContent = '核心 '+core+' 篇　·　拓展 '+(visible.length-core)+' 篇';
    $('guide-empty').hidden = visible.length > 0;
  }
  for (const k of ['track','level','guide-q']) $(k).oninput = filter;
  filter();
  const results = $('source-list');
  let all = [], offset = 0;
  const size = 6;
  function link(url,title) {
    const a = document.createElement('a');
    a.href = url;
    a.textContent = title;
    return a;
  }
  function show(start) {
    offset = start;
    const q = $('source-q').value.trim().toLowerCase(), status = $('guide-status').value;
    const found = all.filter(item => (!status || Boolean(item.guide) === (status === 'yes'))
      && (/^\d+\.\d{1,2}$/.test(q) ? item.chapters.includes(q)
        : [item.id,item.guide,item.title,...item.labels].join(' ').toLowerCase().includes(q)));
    results.replaceChildren();
    found.slice(start,start+size).forEach(item => {
      const row = document.createElement('div');
      const title = link(item.url, (item.title || item.labels[0] || item.id) + ' ↗');
      title.target = '_blank';
      title.rel = 'noopener';
      row.append(title);
      if (item.edition && item.edition!==item.url) row.append(link(item.edition,'会议版'));
      if (item.guide) row.append(link(base+'/article/'+item.id+'/', '读批注'));
      for (const key of item.chapters) row.append(link(base+'/book/'+key.replace('.','-')+'/', '§ '+key));
      results.append(row);
    });
    $('source-count').textContent = found.length ? (start+1)+'–'+Math.min(start+size,found.length)+' / '+found.length : '没有匹配的来源';
    $('s-prev').disabled = !offset;
    $('s-next').disabled = offset+size >= found.length;
  }
  fetch(base+'/papers.json').then(r => r.json()).then(items => {
    all = items;
    $('s-prev').onclick = () => show(offset-size);
    $('s-next').onclick = () => show(offset+size);
    $('source-q').oninput = $('guide-status').oninput = () => show(0);
    show(0);
  }).catch(() => { results.textContent = '索引加载失败，请刷新页面重试。'; });
})();
