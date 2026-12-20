// Small, deterministic counterfactuals for the examples in the margin.
const labs = {
  '1706.03762': ['第三项取指数后的相对权重', 0, 8, 2, k => [
    ['位置一', 1/(2+k)], ['位置二', 1/(2+k)], ['位置三', k/(2+k)],
    '加权输出为 '+fmt((6+9*k)/(2+k))+'。把滑块归零，相当于先屏蔽第三项，再让前两项重新分配权重。', 1]],
  '1810.04805': ['可供抽样的词片数', 20, 600, 200, n => [
    ['遮挡符', n*.12], ['随机词', n*.015], ['保留原词', n*.015],
    '共有 '+fmt(n*.15)+' 个预期预测目标。后两行各占全部位置的 1.5%，实际个数是整数。', 72]],
  '2005.14165': ['每条示例的词元数', 40, 320, 90, n => [
    ['示例用量', n*Math.floor(1800/n)], ['余量', 1800%n], ['固定预留', 248],
    '总上限 2048，可放 '+Math.floor(1800/n)+' 条完整示例。余量放不下下一条时，不能向上取整。',2048]],
  '2005.11401': ['第一篇在第二步的概率（%）', 0, 100, 90, n => [
    ['整句合并', (.9*n+.1*(100-n))/200], ['逐词合并', .25],
    '两篇检索权重各半，第一步各给 0.9 和 0.1。第二步第二篇给 '+fmt(1-n/100)+'。两篇各擅长一步时，哪种合并方式更有利？',.5]],
  '2106.09685': ['学习率（百分之一为一格）',0,15,10,n=>[
    ['下一次输出',36*n/100], ['目标',1],
    '按同一初始梯度更新一次，b 变成 '+fmt(6*n/100)+'。新损失为 '+fmt((36*n/100-1)**2/2)+'，初始损失为 0.5。试着找到刚好越过目标的那一格。',5.4]],
  '2203.02155': ['同题候选数',2,12,9,n=>[
    ['逐对打分',n*(n-1)], ['复用分数',n],
    '能组成 '+n*(n-1)/2+' 对。两种方法的打分次数相差 '+n*(n-2)+' 次。这里只数评分，未计算真实耗时。',132]],
  '2205.14135': ['第三项的指数权重',1,12,2,k=>[
    ['旧块权重',4/(4+k)], ['新块权重',k/(4+k)],
    '旧块平均值为 5，新块为 4。合并读数为 '+fmt((20+4*k)/(4+k))+'。当第三项超过 3，要更新最大值并同时重标定旧块的分子与分母。',1]],
  '2305.13245': ['键值头组数的二次幂指数',0,5,3,n=>[
    ['完整多头',32], ['分组缓存',2**n],
    '分为 '+2**n+' 组，每组 '+32/2**n+' 个查询头。固定序列长度与精度时，每层这条序列节省 '+(32-2**n)+' MiB。',32]],
  '2305.18290': ['偏好系数 β（每格 0.1）',0,20,5,n=>[
    ['甲获选',1/(1+4**(-n/10))],['乙获选',1/(1+4**(n/10))],
    'β 取 '+fmt(n/10)+'，相对赔率固定为 4。标签选甲时，损失为 '+fmt(Math.log1p(4**(-n/10)))+'。这里只改变配对打分，不更新生成概率。',1]],
  '2404.06654': ['需要找齐的线索数',1,16,5,n=>[
    ['找全概率',.9**n],['平均命中比例',.9],
    '每条线索独立且命中率均为九成。即使每条的表现不变，全部找到的概率也只剩 '+fmt(100*.9**n)+'%。',1]],
  '2501.12948': ['四份回答中正确的份数',0,4,2,n=>[
    ['全组平均',n/4],['总体标准差',Math.sqrt(n*(4-n))/4],
    (n===0||n===4) ? '分母为零，不能直接按式 3 相除。' :
    '只用对错奖励。正确回答优势为 '+fmt(Math.sqrt((4-n)/n))+'，错误回答为 −'+fmt(Math.sqrt(n/(4-n)))+'。人数少的一侧，单份优势的绝对值更大。',1]],
  '2509.17765': ['表 2 的并发档位（1、4、6）',1,3,1,k=>[
    ['音频输入',[234,728,1172][k-1]], ['视频输入',[547,1517,2284][k-1]],
    '当前并发数为 '+[1,4,6][k-1]+'。单位为毫秒。三档取自报告的理论首包延迟表，没有对其他并发数作插值。',2284]],
  '2606.19348': ['假设旧缓存占用（GiB）',10,200,100,n=>[
    ['V3.2',n],['V4-Pro',n*.10],['V4-Flash',n*.07],
    '按报告在 1M 上下文的估计比例折算，单位为 GiB。滑块是假设的参照容量，不是实机测量。',200]]
};
function fmt(value) { return String(Number(value.toFixed(4))); }
const host = document.querySelector('.paper-lab');
const spec = labs[document.querySelector('.desk').dataset.doc.split('v')[0]];
if (spec && host) {
  const [label,min,max,start,calculate] = spec;
  const add = (parent,tag,text) => {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    parent.appendChild(el);
    return el;
  };
  host.hidden = false;
  const head = add(host,'div');
  add(head,'strong','改一个数试试');
  const reset = add(head,'button','复原');
  const cap = add(host,'label',label);
  const value = add(cap,'b');
  const slider = add(cap,'input');
  Object.assign(slider,{type:'range',min,max,value:start});
  slider.setAttribute('aria-label',label);
  const bars = add(host,'div');
  const message = add(host,'output');
  function draw(){
    const n = slider.valueAsNumber;
    const rows = calculate(n);
    const limit = rows.pop();
    message.textContent = rows.pop();
    bars.replaceChildren();
    value.textContent = n;
    for (const [name,size] of rows) {
      const row = add(bars,'div');
      add(row,'span',name);
      const track = add(row,'span');
      add(track,'i').style.width = size/limit*100+'%';
      add(row,'b',fmt(size));
    }
  }
  slider.oninput = draw;
  reset.onclick = () => { slider.value = start; draw(); };
  draw();
}
