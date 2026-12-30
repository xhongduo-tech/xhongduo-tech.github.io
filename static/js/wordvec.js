// The examples below use constructed coordinates, not trained word vectors.
const $ = (el, s) => el.querySelector(s);
const fmt = x => x.toLocaleString('zh-CN',{maximumFractionDigits:2});
const heading = (name,tag) => `<div class="wv-head"><strong>${name}</strong><small>${tag}</small></div>`;
const slider = (name,min,max,val,step=1) => `<label class="wv-range">${name}<input type="range" min="${min}" max="${max}" step="${step}" value="${val}"><output></output></label>`;
const draw = (label, height) => `<svg class="wv-plot" viewBox="0 0 360 ${height}" role="img" aria-label="${label}"></svg>`;
function choices(el, names, callback) {
  const bar = document.createElement('div');
  bar.className = 'wv-choices';
  const buttons = names.map((name,i) => {
    const b = document.createElement('button');
    b.type='button'; b.textContent=name;
    b.onclick=()=>{
      buttons.forEach(other=>other.setAttribute('aria-pressed',String(other===b)));
      callback(i);
    };
    b.setAttribute('aria-pressed',String(i===0));
    bar.append(b);
    return b;
  });
  $(el,'.wv-head').after(bar);
}
function arrow(id) {
  return `<defs><marker id="wv-${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 10 5 0 10Z" fill="var(--acc)"/></marker></defs>`;
}
function offset(el) {
  el.innerHTML=heading('平移一个词向量','二维示意')+
    '<div class="wv-equation"></div>'+draw('将左边的方向加到右边的起点，观察查询向量和候选词的距离',177)+
    slider('偏移倍数',0,1.5,1,.05)+'<div class="wv-ranks"></div><div class="wv-result" aria-live="polite"></div>';
  const input=$(el,'input');
  const sets=[['Man','Woman','King','Queen','Prince','Crown'],['France','Paris','Italy','Rome','Venice','Milan']];
  let index=0;
  const project=([x,y])=>[x*83+10,166-y*36];
  const candidates=[[3.2,3.1],[3.62,1.74],[2.35,3.52]];
  function update() {
    const t=input.valueAsNumber, names=sets[index], [a,b,c]=names;
    const q=[3,1+2*t], [x,y]=project(q);
    const scores=candidates.map(([u,v],i)=>({name:names[i+3],value:(u*q[0]+v*q[1])/(Math.hypot(u,v)*Math.hypot(...q))})).sort((a,b)=>b.value-a.value);
    $(el,'output').textContent=t.toFixed(2)+'×';
    $(el,'.wv-equation').innerHTML=`<i>q</i> = <b>${c}</b> + ${t===1?'':fmt(t)+' × '}(<b>${b}</b> − <b>${a}</b>)`;
    $(el,'svg').innerHTML=arrow('offset')+`
      <path d="M93 58H259M93 130H259M259 14V130" class="wv-guide"/>
      <path d="M93 124V64" class="wv-vector" marker-end="url(#wv-offset)"/>
      <circle cx="93" cy="58" r="4" class="wv-dot"/><circle cx="93" cy="130" r="4" class="wv-dot"/>
      <text x="93" y="43">${b}</text><text x="93" y="150">${a}</text>
      <text x="259" y="150">${c}</text><circle cx="259" cy="130" r="4" class="wv-dot"/>
      <text x="148" y="99" class="wv-blue">${b} − ${a}</text>
      ${candidates.map((v,i)=>{
        const [u,r]=project(v);
        return `<circle cx="${u}" cy="${r}" r="4" fill="${names[i+3]===scores[0].name?'var(--wv-green)':'var(--line-2)'}"/><text class="wv-candidate" x="${i===2?u-28:u+25}" y="${r+4}">${names[i+3]}</text>`;
      }).join('')}
      ${t>.1?`<path class="wv-vector" d="M259 125V${y+4}" marker-end="url(#wv-offset)"/>`:''}
      <circle cx="${x}" cy="${y}" r="5.2" fill="var(--bg)" stroke="var(--acc)" stroke-width="2.5"/>
      <text class="wv-blue" x="${x-14}" y="${y+4}">q</text>`;
    $(el,'.wv-ranks').innerHTML=scores.map(({name,value})=>
      '<div><span>'+name+'</span><b>'+value.toFixed(4)+'</b></div>').join('');
    $(el,'.wv-result').innerHTML=`三个候选中，<b>${scores[0].name}</b> 最接近 <i>q</i>，余弦相似度为 ${scores[0].value.toFixed(4)}，领先第二名 ${(scores[0].value-scores[1].value).toFixed(4)}。坐标为教学示例。`;
  }
  choices(el,['人物关系','国家与首都'],i=>{index=i;update();});
  input.oninput=update;
  update();
}
function predict(el) {
  el.innerHTML=heading('谁来预测谁？','图 1 · 交互重绘')+draw('改变中心词的预测方向和上下文大小',160)+slider('窗口半径',1,3,2)+'<div class="wv-result" aria-live="polite"></div>';
  const words=['清晨','我','喜欢','喝','一杯','热','咖啡'];
  let skip=false;
  const input=$(el,'input');
  function update() {
    const r=input.valueAsNumber, visible=words.filter((_,j)=>j!==3 && Math.abs(3-j)<=r);
    $(el,'output').textContent=r;
    const box=(w,x,y,active)=>`<rect x="${x-24}" y="${y-14}" width="48" height="28" rx="6" stroke="${active?'var(--acc)':'var(--line-2)'}" fill="${active?'var(--acc-bg)':'var(--bg)'}"/><text x="${x}" y="${y+4}">${w}</text>`;
    $(el,'svg').innerHTML=arrow('net')+
      visible.map((word,i)=>{
        const x=180+(i-(visible.length-1)/2)*57;
        return box(word,x,skip?135:24,false)+`<path d="${skip?'M180 93L'+x+' 117':'M'+x+' 41L180 66'}" class="wv-vector" marker-end="url(#wv-net)"/>`;
      }).join('')+
      box('喝',180,skip?24:135,true)+
      '<rect x="136" y="66" width="88" height="27" rx="13" fill="var(--acc)"/>'+
      `<text x="180" y="84" style="fill:white">${skip?'中心词向量':'向量平均'}</text>
      <path class="wv-vector" d="${skip?'M180 40V64':'M180 94V118'}" marker-end="url(#wv-net)"/>`;
    $(el,'.wv-result').innerHTML=skip?`以「喝」为输入，分别预测${visible.join('、')}，共 <b>${2*r} 个目标</b>。`:`把 ${2*r} 个上下文向量取平均，预测中间的「喝」，共 <b>1 个目标</b>。`;
  }
  choices(el,['CBOW','Skip-gram'],i=>{skip=!!i;update();});
  input.oninput=update; update();
}
function cosine(el) {
  el.innerHTML=heading('从查询向量到最近邻','余弦相似度')+
   '<div class="wv-equation">cos θ = (q · v) / (‖q‖ ‖v‖)</div>'+draw('向量夹角变化示意',128)+
   slider('夹角 θ',0,180,25)+'<div class="wv-result"></div>';
  const input=$(el,'input');
  function update(){
    const t=input.valueAsNumber, r=t*Math.PI/180;
    $(el,'svg').innerHTML=arrow('angle')+`<path class="wv-guide" d="M80 108A100 100 0 0 1 280 108"/>
      <path class="wv-vector" d="M180 108H280" marker-end="url(#wv-angle)"/>
      <path class="wv-vector" style="stroke:var(--wv-green)" d="M180 108L${180+90*Math.cos(r)} ${108-90*Math.sin(r)}"/>
      <text x="297" y="112">q</text><text x="${180+102*Math.cos(r)}" y="${112-100*Math.sin(r)}">v</text>`;
    $(el,'output').textContent=t+'°';
    $(el,'.wv-result').innerHTML=`相似度 <b>${Math.cos(r).toFixed(3)}</b>，距离 1 − cos θ = ${(1-Math.cos(r)).toFixed(3)}。q 是算出的向量，v 是候选词。角度越小，方向越接近。`;
  }
  input.oninput=update; update();
}
function windowLab(el) {
  const words=['清晨','我','在','家','慢慢','喝','一杯','刚','泡','好','的','茶'];
  el.innerHTML=heading('哪些词会进入训练窗口？','C = 5')+
    '<div class="wv-sentence" role="group" aria-label="选择中心词"></div>'+
    slider('本次半径 R',1,5,3)+'<div class="wv-result" aria-live="polite"></div>'+
    '<div class="wv-parts"></div><div class="wv-result">点一个词移动中心。柱长表示随机半径下，每个距离的单个邻居入选的概率。</div>';
  const input=$(el,'input');
  let center=5;
  const buttons=words.map((word,i)=>{
    const b=document.createElement('button');
    b.type='button';
    b.textContent=word;
    b.onclick=()=>{center=i;update();};
    $(el,'.wv-sentence').append(b);
    return b;
  });
  function update() {
    const r=input.valueAsNumber, targets=[];
    $(el,'output').textContent=r;
    buttons.forEach((b,i)=>{
      b.setAttribute('aria-pressed',String(i===center));
      const inRange=i!==center && Math.abs(i-center)<=r;
      b.classList.toggle('included',inRange);
      if(inRange) targets.push(words[i]);
    });
    let expected=0;
    $(el,'.wv-parts').innerHTML=Array.from({length:5},(_,j)=>{
      const d=j+1, p=(6-d)/5;
      const count=Number(center>=d)+Number(center+d<words.length);
      expected+=count*p;
      return '<div><span>距离 '+d+' · '+count+' 个词</span><i style="--amount:'+p*100+'%"></i><b>'+p*100+'%</b></div>';
    }).join('');
    $(el,'.wv-result').innerHTML='用「'+words[center]+'」预测'+targets.join('、')+'，共 <b>'+targets.length+' 个目标</b>。'+
      (targets.length<2*r?'句子边界截去了 '+(2*r-targets.length)+' 个位置。':'')+
      '若 R 在 1 到 5 间均匀抽取，这个位置平均产生 <b>'+fmt(expected)+'</b> 个目标。';
  }
  input.oninput=update;
  update();
}
const params={
 E:['训练轮数',1,10,3,1],T:['语料词数',1000,100000,10000,1000],Q:['每词成本',10,500,100,10],
 N:['上下文词数',1,12,8,1],D:['向量维度',50,600,100,50],H:['隐藏层宽度',50,1000,500,50],V:['词表大小',10,20,15,1],C:['最大距离',1,10,5,1]
};
const formulas=[
 ['E × T × Q','ETQ','把一次训练的单位成本乘以每轮的词数，再乘训练轮数。',({E,T,Q})=>[['总量 O',E*T*Q]]],
 ['ND + NDH + HV','NDHV','先查表，再做稠密投影，最后给词表中的每个词打分。',({N,D,H,V})=>[['输入 ND',N*D],['投影 NDH',N*D*H],['输出 HV',H*V]]],
 ['H² + HV','HV','循环矩阵把 H 维状态映射回 H 维，输出层再投到 V 个词。',({H,V})=>[['循环 H²',H*H],['输出 HV',H*V]]],
 ['ND + D log₂ V','NDV','把 N 个 D 维词向量合在一起，只沿树走一次。这里用平衡树近似。',({N,D,V})=>[['输入 ND',N*D],['路径 D log₂ V',D*Math.log2(V)]]],
 ['C (D + D log₂ V)','CDV','按论文的比例式估计，用最大距离 C 表示窗口规模。实际每次有几个目标取决于抽到的半径和句子边界。',({C,D,V})=>[['输入 CD',C*D],['路径 CD log₂ V',C*D*Math.log2(V)]]]
];
function cost(el) {
  const num=Number(el.dataset.equation);
  const [eq,keys,explain,calc]=formulas[num-1];
  const canSwitch=num===2 || num===3;
  let tree=false;
  el.innerHTML=heading('式（'+num+'）','计算量估算')+'<div class="wv-equation"></div><div class="wv-result"></div>'+
    [...keys].map(k=>slider(k+'　'+params[k][0],...params[k].slice(1))).join('')+
    '<div class="wv-parts"></div><div class="wv-result" aria-live="polite"></div>';
  function update(){
    const values={};
    el.querySelectorAll('input').forEach((input,i)=>{
      const k=keys[i];
      values[k]=k==='V'?2**input.valueAsNumber:input.valueAsNumber;
      input.nextElementSibling.textContent=fmt(values[k]);
    });
    const {V,H}=values;
    const rows=calc(values);
    const sum=()=>rows.reduce((a,v)=>a+v[1],0);
    const base=sum();
    if(tree) rows[rows.length-1]=['路径 H log₂ V',H*Math.log2(V)];
    const total=sum();
    $(el,'.wv-equation').textContent=(num===1?'O':'Q')+(tree?' ≈ ':' = ')+(tree?eq.replace('HV','H log₂ V'):eq);
    $(el,'.wv-result').textContent=tree?'平衡二叉树只走 '+Math.log2(V)+' 层，每层和 '+H+' 维隐藏状态做一次内积。实际哈夫曼树的深度随词频变化。':explain;
    $(el,'.wv-parts').innerHTML=rows.map(([s,v])=>'<div><span>'+s+'</span><i style="--amount:'+v/total*100+'%"></i><b>'+fmt(v)+'</b></div>').join('');
    const [name,value]=rows.reduce((a,b)=>a[1]>=b[1]?a:b);
    const breakdown=rows.length>1?'其中 '+name+' 占 <b>'+fmt(value/total*100)+'%</b>。':'';
    const saving=tree?'与全词表输出相比，总量降至原来的 <b>'+fmt(100*total/base)+'%</b>。':'';
    el.lastElementChild.innerHTML='合计约 <b>'+fmt(total)+'</b> 个计算单位。'+breakdown+saving+'这里只估算规模，不代表实测耗时。';
  }
  if(canSwitch) choices(el,['全词表输出','分层 softmax'],i=>{tree=!!i;update();});
  el.oninput=update;
  update();
}
const labs={offset,predict,cosine,window:windowLab,cost};
document.querySelectorAll('.wv-lab').forEach(el=>labs[el.dataset.lab](el));
function compare(table) {
  const t=$(table,'table'), output=document.createElement('div');
  output.className='wv-result';
  output.setAttribute('aria-live','polite');
  table.append(output);
  const rows=[...t.tBodies[0].rows];
  const headers=[...t.tHead.rows[0].cells];
  const labels=table.dataset.table==='2'?headers.slice(1):headers.filter(h=>['语义','句法','总分','MSR'].includes(h.textContent));
  function show(col) {
    const index=col.cellIndex;
    labels.forEach(h=>$(h,'button').setAttribute('aria-pressed',String(h===col)));
    const scores=rows.map(r=>Number(r.cells[index].textContent));
    const best=Math.max(...scores), high=rows[scores.indexOf(best)];
    rows.forEach((r,i)=>{
      [...r.cells].forEach(c=>c.classList.toggle('wv-chosen',c.cellIndex===index));
      r.cells[index].style.setProperty('--amount',scores[i]+'%');
      r.cells[index].classList.toggle('wv-best',scores[i]===best);
    });
    const model=high.cells[0].textContent+(table.dataset.table==='2'?' 维':table.dataset.table==='3'?'':' · '+high.cells[1].textContent+' 维');
    const gap=fmt(best-[...scores].sort((a,b)=>b-a)[1]);
    output.innerHTML=`<b>${col.textContent} · ${model} 最高，${best}%</b>，领先第二名 ${gap} 个百分点。点击列名切换比较。`;
  }
  if (table.dataset.table==='3') {
    const chart=document.createElement('div');
    chart.className='wv-comparison';
    output.before(chart);
    chart.innerHTML=labels.map(h=>{
      const [cbow,skip]=rows.slice(-2).map(r=>Number(r.cells[h.cellIndex].textContent));
      return '<div><span>'+h.textContent+'</span><span class="wv-pair"><i style="width:'+cbow+'%">'+cbow+'</i><i style="width:'+skip+'%">'+skip+'</i></span><b>'+(cbow>skip?'CBOW':'Skip-gram')+' +'+Math.abs(cbow-skip)+'</b></div>';
    }).join('')+'<small>蓝色为 CBOW，绿色为 Skip-gram。右侧为领先的百分点。</small>';
  }
  labels.forEach(h=>{
    const b=document.createElement('button');
    b.textContent=h.textContent; b.onclick=()=>show(h); h.replaceChildren(b);
  });
  show(labels.find(h=>h.textContent==='总分') || labels[0]);
}
document.querySelectorAll('.wv-table:is([data-table="2"],[data-table="3"],[data-table="4"],[data-table="5"],[data-table="6"])').forEach(compare);

const viewer = document.getElementById('viewer');
const notes = [...document.querySelectorAll('.annotation')];

// Hit-test the ink without intercepting native PDF selection.
const hint=document.createElement('div');
hint.className='wv-gloss';
hint.hidden=true;
document.querySelector('.wordvec').append(hint);
// Cross-reference a phrase without moving either reading pane.
const paired = [];
function clearPair() {
  for (const el of paired) el.classList.remove('wv-linked');
  paired.length=0;
}
function pair(term) {
  clearPair();
  const note=term.closest('.annotation');
  const number=notes.indexOf(note)+1;
  const index=[...note.querySelectorAll('[data-boxes]')].indexOf(term);
  const ink=viewer.querySelectorAll('.highlight[data-num="'+number+'"] [data-term="'+index+'"]');
  paired.push(...ink);
  for (const el of paired) el.classList.add('wv-linked');
}
let hovered;
function hideHint() {
  hint.hidden=true;
  clearPair();
  hovered=null;
}
function showHint(target) {
  if (hovered===target) return;
  hideHint();
  hovered=target;

  const n=notes[Number(target.closest('.highlight').dataset.num)-1];
  const heading=document.createElement('strong');
  if (target.dataset.gloss) {
    const term=n.querySelectorAll('[data-boxes]')[Number(target.dataset.term)];
    pair(term);
    heading.append($(term,'span').cloneNode(true),target.dataset.gloss);
    hint.replaceChildren(heading,term.dataset.context);
  } else {
    heading.textContent=$(n,'.pin').dataset.summary;
    hint.replaceChildren(heading,'点击在中文版阅读此段');
  }
  hint.hidden=false;
  const pane=viewer.getBoundingClientRect(), r=target.getBoundingClientRect();
  hint.style.maxWidth=Math.min(pane.width-10,380)+'px';
  const left=Math.max(pane.left+4,Math.min(pane.right-hint.offsetWidth-4,(r.left+r.right-hint.offsetWidth)/2));
  hint.style.left=left+'px';
  hint.style.top=(r.top-pane.top>hint.offsetHeight+6?r.top-hint.offsetHeight-6:Math.min(r.bottom+6,innerHeight-hint.offsetHeight-5))+'px';
}
function hintAt(e) {
  const sheet=e.target.closest('.pdf-sheet');
  if(!sheet) return hideHint();
  if(e.target.closest('.wv-marker')) return showHint(e.target);
  for(const ink of sheet.querySelectorAll('[data-gloss]')) {
    const r=ink.getBoundingClientRect();
    if(e.clientX>=r.left && e.clientX<=r.right && e.clientY>=r.top-1 && e.clientY<=r.bottom+2) return showHint(ink);
  }
  hideHint();
}
viewer.addEventListener('pointermove',e=>{
  if(e.pointerType==='mouse' && !e.buttons) hintAt(e);
});
viewer.addEventListener('click',e=>{
  if(e.target.closest('button') || !getSelection()?.isCollapsed) return;
  hintAt(e);
  if(!hint.hidden) e.stopImmediatePropagation();
},true);
document.querySelector('.wordvec').addEventListener('paperlayout',hideHint);
for (const event of ['pointerleave','pointerdown','scroll']) viewer.addEventListener(event,hideHint,{passive:true});
window.addEventListener('resize',hideHint);
document.addEventListener('keydown',hideHint);
