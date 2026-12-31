// Each topic opens with one small, reproducible example. The full lab uses
// the same drawing at the chosen inputs, including non-default overheads.
(() => {
  const node = (tag, text) => {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    return el;
  };
  function lane(root, label, limit, value) {
    const row = node('div'), track = node('div');
    row.className = 'diagram-row';
    row.append(node('span',label),track,node('b',value));
    root.append(row);
    return (start, end, variant, label) => {
      const bar = node('i',label);
      bar.style.left = 100*start/limit+'%';
      bar.style.width = 100*(end-start)/limit+'%';
      bar.className = variant;
      track.append(bar);
    };
  }
  const demos = {
    'weight-stream': {
      label:'权重分块', choices: [1,2,4,8,16,32], initial: 4, unit:' 块',
      draw(root, n, ms=25) {
        const read = 8/n + ms/1000, copy = 4/n;
        const total = n*read + copy;
        const disk = lane(root,'读取',total,(n*read).toFixed(3)+' s');
        const device = lane(root,'传输',total,total.toFixed(3)+' s');
        for (let i=0; i<n; i++) {
          const t = (i+1)*read;
          disk(i*read,t,'solid',n<=8 ? i+1 : '');
          device(t,t+copy,'light');
        }
        return '读取 8 GiB/s，传输 16 GiB/s，每块调度 '+ms+' ms。读完一块就传到设备，最后一块还需 '+copy.toFixed(3)+' 秒。共用 '+total.toFixed(3)+' 秒。';
      }
    },
    'kv-blocks': {
      label:'请求 C 的长度', choices:[15,16,17,32,33], initial:17, unit:' token',
      inputs: n => [16,n,3],
      draw(root, block, n, minBlocks=0) {
        const lengths = [15,16,n], counts = lengths.map(len=>Math.ceil(len/block));
        const limit = Math.max(minBlocks,...counts)*block;
        lengths.forEach((len,i)=>{
          const add = lane(root,'ABC'[i]+' · '+len,limit,counts[i]+' 块');
          for (let j=0; j<counts[i]; j++) {
            const start = j*block;
            add(start,start+block,'unused');
            add(start,Math.min(len,start+block),'solid');
          }
        });
        const total = counts.reduce((a,b)=>a+b)*block;
        return '每块 '+block+' 个槽，每个 token 占 128 KiB。斜线表示 '+(total-31-n)+' 个空槽，三条请求共分配 '+total/8+' MiB。';
      }
    },
    'batch-queue': {
      label:'请求 A 的长度', choices:[2,4,6,8,12,16], initial:8, unit:' token',
      draw(root,n,extra=0) {
        const slots = [n,2], refill = [[],[]];
        for (const name of ['C','D']) {
          const i = slots[0]<=slots[1] ? 0 : 1;
          refill[i].push([slots[i],name]);
          slots[i]+=2;
        }
        const end = Math.max(...slots), limit = Math.max((n+2)*10,end*(10+extra));
        for (const fixed of [true,false]) {
          const step = fixed ? 10 : 10+extra;
          const rounds = fixed ? n+2 : end;
          for (let i=0; i<2; i++) {
            const add = lane(root,(fixed?'固定 ':'补位 ')+(i+1),limit,i?'':rounds*step+' ms');
            add(0,(i?2:n)*step,'solid',i?'B':'A');
            const jobs = fixed ? [[n,i?'D':'C']] : refill[i];
            for (const [start,name] of jobs) add(start*step,(start+2)*step,'light',name);
          }
        }
        return 'A 生成 '+n+' 个 token，B、C、D 各生成 2 个。固定批次用 '+(n+2)+' 轮，连续补位用 '+end+' 轮，每轮分别耗时 10 和 '+(10+extra)+' ms。';
      }
    }
  };
  function render(root, demo, inputs) {
    const plot = node('div');
    plot.setAttribute('aria-hidden','true');
    const caption = node('p',demo.draw(plot,...inputs));
    root.replaceChildren(plot,caption);
  }
  for (const section of document.querySelectorAll('[data-demo]')) {
    const demo = demos[section.dataset.demo];
    if (!demo) continue;
    const controls = section.querySelector('.demo-controls');
    const chart = section.querySelector('.lab-diagram');
    chart.setAttribute('role','status');
    controls.append(node('span',demo.label));
    for (const n of demo.choices) {
      const button = node('button',n+demo.unit);
      button.type = 'button';
      button.onclick = () => {
        for (const other of controls.querySelectorAll('button')) other.setAttribute('aria-pressed',other===button);
        render(chart,demo,demo.inputs ? demo.inputs(n) : [n]);
      };
      controls.append(button);
      if (n===demo.initial) button.click();
      else button.setAttribute('aria-pressed','false');
    }
    section.hidden = false;
  }
  for (const box of document.querySelectorAll('[data-bench]')) {
    const demo = demos[box.dataset.bench];
    if (!demo) continue;
    const diagram = node('div');
    diagram.className = 'lab-diagram';
    box.addEventListener('labchange', event => {
      if (!diagram.isConnected) box.querySelector('.bench-plot').before(diagram);
      render(diagram,demo,event.detail);
    });
  }
})();
