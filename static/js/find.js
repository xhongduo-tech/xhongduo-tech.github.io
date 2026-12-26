// Separate promises let a quick catalogue query overtake a cold annotation fetch.
const indexes = new Map();
const scopes = { book:['章','节','点','案例'], paper:['精读','论文','路线'], lab:['项目','专题','研究','要点','实验'], notes:['批注'] };
let last;
self.onmessage = async ({data:{query, scope, id, base}}) => {
  last = id;
  const file = scope === 'notes' ? 'search.json' : 'catalog.json';
  try {
    if (!indexes.has(file)) indexes.set(file, fetch(base + '/' + file).then(r => {
      if (!r.ok) throw Error(r.status);
      return r.json();
    }));
    const index = await indexes.get(file);
    if (last !== id) return;
    const words = query.toLowerCase().split(/\s+/).sort((a,b) => b.length - a.length);
    const matches = [];
    for (const row of index) {
      if (scope !== 'all' && !scopes[scope].includes(row.k)) continue;
      const title = row.t.toLowerCase();
      const text = (row.s + ' ' + (row.x || '')).toLowerCase();
      if (!words.every(w => title.includes(w) || text.includes(w))) continue;
      let score = ['章','节','精读','研究','项目','专题'].includes(row.k) ? 2 : 0;
      for (const word of words) score += title === word ? 12 : title.startsWith(word) ? 7 : title.includes(word) ? 5 : 0;
      matches.push({row, score});
    }
    matches.sort((a,b) => b.score-a.score);
    const rows = matches.slice(0,40).map(({row:{t,k,s,u,x}}) => {
      const pos = x?.toLowerCase().indexOf(words[0]) ?? -1;
      if ((scope === 'notes' || (k === '精读' && !t.toLowerCase().includes(words[0]))) && pos >= 0) s += '　' + (pos > 20 ? '…' : '') + x.slice(Math.max(0,pos-20), pos+55);
      return {t,k,s,u};
    });
    postMessage({id,words,rows,total:matches.length});
  } catch {
    indexes.delete(file);
    postMessage({id,failed:true});
  }
};
