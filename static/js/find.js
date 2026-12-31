// A catalogue query can overtake a cold annotation download.
const indexes = new Map();
const scopes = { book:['章','节','点','案例','实验','算力','图书','专题','研究','要点'], paper:['精读','论文','路线'], lab:['实验','图书','专题','研究','要点','算力'], notes:['批注'] };
let last;

async function load(base, notes) {
  if (notes && self.DecompressionStream) {
    const res = await fetch(base + '/notes-v1.json.gz');
    if (res.ok) {
      // Some hosts decode .gz on delivery. Check the bytes before expanding.
      const blob = await res.blob();
      const magic = new Uint8Array(await blob.slice(0,2).arrayBuffer());
      const body = magic[0] === 31 && magic[1] === 139
        ? blob.stream().pipeThrough(new DecompressionStream('gzip')) : blob;
      return {groups:await new Response(body).json()};
    }
  }
  const res = await fetch(base + (notes ? '/search.json' : '/catalog.json'));
  if (!res.ok) throw Error(res.status);
  return {rows:await res.json()};
}

self.onmessage = async ({data:{query, scope, id, base}}) => {
  last = id;
  const notes = scope === 'notes';
  if (!indexes.has(notes)) indexes.set(notes,load(base,notes));
  const loading = indexes.get(notes);
  try {
    const index = await loading;
    if (last !== id) return;
    const words = query.toLowerCase().split(/\s+/).sort((a,b) => b.length - a.length);
    const fold = query.toLowerCase() !== query.toUpperCase() ? v=>v.toLowerCase() : v=>v;
    const buckets = new Map();
    let total = 0;
    function consider(t,k,s,x='',u,paper='',number='') {
      const title = fold(t), text = fold(x), description = fold(s);
      let score = ['章','节','精读','研究','实验','图书','专题'].includes(k) ? 2 : 0;
      for (const w of words) {
        if (title.includes(w)) score += title === w ? 12 : title.startsWith(w) ? 7 : 5;
        else if (!text.includes(w) && !description.includes(w) && !fold(paper).includes(w)) return;
      }
      total++;
      // Stable order within a score. No need to sort or retain thousands of hits.
      if (!buckets.has(score)) buckets.set(score,[]);
      const bucket = buckets.get(score);
      if (bucket.length >= 40) return;
      if (paper) s = paper + ' · ' + s;
      const pos = text.indexOf(words[0]);
      if ((notes || (k==='精读' && !title.includes(words[0]))) && pos>=0) {
        s += '　' + (pos>20?'…':'') + x.slice(Math.max(0,pos-20),pos+55);
      }
      bucket.push({t,k,s,u:u+number});
    }
    if (index.groups) {
      for (const [url,paper,entries] of index.groups) {
        for (const [id,heading,ref,text] of entries) consider(heading,'批注',ref,text,url,paper,id);
      }
    } else {
      for (const {t,k,s,x,u} of index.rows) {
        if (scope === 'all' || scopes[scope].includes(k)) consider(t,k,s,x,u);
      }
    }
    const rows = [...buckets.keys()].sort((a,b)=>b-a).flatMap(score=>buckets.get(score)).slice(0,40);
    postMessage({id,words,rows,total});
  } catch {
    if (indexes.get(notes) === loading) indexes.delete(notes);
    if (last === id) postMessage({id,failed:true});
  }
};
