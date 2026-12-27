// Deterministic teaching models. The downloadable Python examples provide
// an independent check at the defaults. Inputs always use the displayed units.
(() => {
  const models = {
    'gradient-buckets': {
      controls: [['单向有效带宽',[1,2,4,8],2,'GB/s'],['启动开销',[0,1,4,10,18],1,'ms'],['第一组额外延迟',[0,6,18,42],0,'ms']],
      run(rate, setup, delay) {
        const ready = [10+delay,25,40,55];
        const rows = [1,2,4].map(size => {
          let end = 0;
          for (let i=0; i<4; i+=size) {
            end = Math.max(end,...ready.slice(i,i+size)) + setup + 24*size/rate;
          }
          return [4/size+' 桶',end];
        });
        const first = Math.min(...rows.map(r=>r[1]));
        const best = rows.filter(r=>r[1]===first).map(r=>r[0]).join('、');
        return ['ms', rows, best+' 最早在 '+first+' ms 开始更新。扣除 55 ms 反向计算，仍要等待 '+(first-55)+' ms。'];
      }
    },
    'rack-survival': {
      controls: [['单柜失效概率',[0,2,10,25],10,'%'],['主机本地异常概率',[0,1,10,20],10,'%']],
      run(rack, host) {
        const r = rack/100, h = host/100;
        const same = ((1-r)*(1-h*h))**2;
        const extra = 2*r*(1-r)*(1-h)**2;
        const local = 1-(1-(1-r)*(1-h)**2)**2;
        return ['%', [['同片同柜',same*100],['跨柜可拼',(same+extra)*100],['跨柜限本地',local*100]],
          '同样允许拼接，分散副本比同柜放置多恢复 '+Number((100*extra).toFixed(3))+' 个百分点。固定跨柜放置，允许拼接多恢复 '+Number((100*(same+extra-local)).toFixed(3))+' 个百分点。',100];
      }
    },
    'residual-sampling': {
      controls: [['草稿 A',[0,10,30,45,60],30,'%'],['草稿 B',[0,10,20,30,40],20,'%']],
      run(a,b) {
        const p = [60,30,10], q = [a,b,100-a-b];
        const keep = p.map((v,i)=>Math.min(v,q[i]));
        const rate = keep.reduce((x,y)=>x+y);
        const rest = 100-rate;
        const naive = keep.map((k,i)=>k+rest*p[i]/100);
        const gap = keep.map((v,i)=>p[i]-v);
        const refill = rest ? gap.map(v=>v/rest) : [0,0,0];
        const corrected = keep.map((k,i)=>k+rest*refill[i]);
        const distance = result => result.reduce((s,v,i)=>s+Math.abs(v-p[i]),0)/2;
        return ['%', [['接受草稿',rate],['直接重抽偏差',distance(naive)],['补缺口偏差',distance(corrected)]],
          '草稿 C 占 '+q[2]+'%。直接重抽后 A、B、C 分别占 '+naive.join('%、')+'%。'+
          (rate===100?'全部接受，无需回退。':'按每百份计，正确做法还需分别补 '+gap.join('、')+' 份。')+' 偏差用总变差距离表示。',100];
      }
    },
    'frame-backlog': {
      controls: [['推理耗时',[30,40,60,80,110],60,'ms'],['亮灯起始帧',[1,2,3,5,7,12,16],2],['持续帧数',[1,2,3,4],1]],
      run(ms, first, count) {
        function replay(latest) {
          let age = 0, time = 0, alert, processed = 0;
          for (let i=0; i<20; i++) {
            time = Math.max(time,40*i);
            if (latest) i = Math.min(19,Math.floor(time/40));
            time += ms;
            processed++;
            age = Math.max(age,time-40*i);
            if (alert===undefined && i>=first && i<first+count) alert = time-40*first;
          }
          return {age,processed,alert:alert===undefined?'漏检':alert+' ms'};
        }
        const fifo = replay(false), last = replay(true);
        return ['ms',[['顺序最大年龄',fifo.age],['最新最大年龄',last.age]],
          '顺序处理 20 帧，告警延迟 '+fifo.alert+'。只取最新时处理 '+last.processed+' 帧，'+
          (last.alert==='漏检'?'亮灯期间的帧全部丢失，发生漏检。':'告警延迟 '+last.alert+'。')];
      }
    },
    'agent-bounds': {
      controls: [['已补核',[0,5,10,15,20],0,'项'],['每五项成功',[0,1,2,3,4,5],3,'项'],['要求提升',[0,2,4,8],2,'个百分点']],
      run(checked, passed, margin) {
        const low = 64 + checked*passed/5, high = low + 20-checked, goal = 68+margin;
        const status = low>=goal ? '即便余下全失败也达标' : high<goal ? '即便余下全成功也不达标' : '证据不足，仍需核对';
        return ['%', [['成功率下界',low],['成功率上界',high],['发布门槛',goal]],
          '旧版 68 项成功。新版已确认 '+low+' 项成功、'+(80+checked-low)+' 项失败、'+(20-checked)+' 项待核。按本批门槛，'+status+'。',100];
      }
    },
    'replay-key': {
      controls: [['初始间隔',[40,80,160],40,'ms'],['连续丢失回复',[0,1,2,3,4],4,'次'],['保留时间',[0,120,240,280,281,600,640,1250],600,'ms']],
      run(base, lost, ttl) {
        const commits = [];
        let expiry = 0, t = 0;
        for (let i=0; i<=lost; i++) {
          if (t>=expiry) {
            commits.push(t);
            expiry = t+ttl;
          }
          if (i<lost) t += base*2**i;
        }
        return ['次',[['到达请求',lost+1],['生效写入',commits.length],['收到成功回复',1]],
          '写入发生在 '+commits.join('、')+' ms。最终在 '+t+' ms 收到回复。'+(commits.length>1?'多写了 '+(commits.length-1)+' 次。':'只执行一次。'),5];
      }
    },
    'restart-drill': {
      controls: [['目标步数',[100,150,200],100],['存档步数',[10,20,30,40,50],40],['故障步数',[55,60,70,80,90],60]],
      run(steps, snap, fault) {
        const replay = fault-snap;
        return ['步', [['已经落盘',snap],['需要重放',replay],['尚未执行',steps-fault]],
          '恢复后两个进程分别从样本 '+snap*16+' 和 '+(snap*16+1)+' 继续。共重放 '+replay*16+' 条样本，累计执行 '+(steps+replay)+' 次更新。这里仅预演样本顺序。', steps];
      }
    },
    'voice-replay': {
      controls: [['音频帧长',[10,20,40],20,'ms'],['检测延迟',[0,15,45,90,150],45,'ms'],['播放缓冲',[0,10,40,80,300],40,'ms']],
      run(frame, detect, buffer) {
        const align = t => Math.ceil(t/frame)*frame;
        const start = 1120+buffer+align(100);
        const stop = Math.min(start+align(600),align(1433+detect)+buffer);
        return ['ms', [['首音等待',start-1000],['残余播放',stop-Math.max(start,1433)],['未连续交付',3*frame]],
          '合成回放在第 '+stop+' 毫秒停下。'+(start>1433?'用户打断时第一声还没响。':'')+'重连时第 5 帧缺失，已收到的第 6 帧也得等待。'];
      }
    },
    'judge-panel': {
      controls: [['每题尝试次数',[1,2,3,4],2]],
      run(k) {
        // Manual success counts from the eight paired tasks in judge-panel.py.
        const tasks = [[4,4],[2,3],[2,0],[2,2],[1,2],[3,4],[1,0],[0,1]];
        const all = n => {
          let p=1;
          for (let j=0;j<k;j++) p*=Math.max(0,n-j)/(4-j);
          return p;
        };
        const any = n => 1-all(4-n);
        const mean = (i,metric) => tasks.reduce((s,pair)=>s+metric(pair[i]),0)*100/tasks.length;
        // Enumerate all possible ordered resamples of the four task groups.
        const delta = tasks.map(([a,b])=>any(b)-any(a));
        const groups = [0,2,4,6].map(i=>(delta[i]+delta[i+1])/2);
        let draws=[0];
        for (let i=0;i<4;i++) draws=draws.flatMap(s=>groups.map(d=>s+d/4));
        draws.sort((a,b)=>a-b);
        const quantile = q => Number((100*draws[Math.floor(q*(draws.length-1))]).toFixed(2));
        return ['%', [['旧版至少一次',mean(0,any)],['新版至少一次',mean(1,any)],
          ['旧版每次成功',mean(0,all)],['新版每次成功',mean(1,all)]],
          '按人工标签枚举四组任务的 256 种有放回抽样。覆盖率差值（新减旧）的中间 95% 范围为 '+quantile(.025)+' 至 '+quantile(.975)+' 个百分点。下载脚本用随机抽样近似。',100];
      }
    },
    'weight-stream': {
      controls: [['分块数', [1,2,4,8,16,32,64], 8], ['每块开销', [0,5,10,25,50,100,200], 25, 'ms']],
      run(n, ms) {
        const read = 8/n + ms/1000, copy = 4/n;
        const elapsed = read + copy + (n-1)*Math.max(read,copy);
        return ['s', [['整块加载',12+ms/1000],['分块流水', elapsed],['读取耗时',n*read]],
          '前一块传输时读下一块。最后一块还需 ' + (4/n).toFixed(3) + ' 秒才能传完。'];
      }
    },
    'batch-roof': {
      controls: [['批大小', [1,8,16,32,50,64,100,128,256],16],['算力上限',[25,50,100,150,200],100,'TFLOP/s']],
      run(batch,flops) {
        const math = 16*batch/flops, step = Math.max(8,math);
        return ['ms', [['权重读取',8],['矩阵计算',math],['单步下界',step]],
          (math === 8 ? '两项恰好相等' : math > 8 ? '计算时间更长' : '权重读取更慢') +
          '，理想吞吐上界约为 ' + Math.round(1000*batch/step).toLocaleString() + ' token/s。'];
      }
    },
    'kv-blocks': {
      controls: [['每块槽位',[4,8,16,32,64],16],['第三条长度',[1,8,15,16,17,24,31,32,33,48,64],17,'token']],
      run(block,n) {
        const count = [15,16,n].reduce((v,x)=>v+Math.ceil(x/block),0);
        const used = (31+n)/8, allocated = count*block/8;
        return ['MiB', [['有效负载',used],['实际分配',allocated],['末块空槽',allocated-used]],
          '共 ' + count + ' 个物理块，' + (count*block-31-n) + ' 个位置空闲。按每条 64 个位置预留则需 24 MiB。'];
      }
    },
    'scale-error': {
      controls: [['位宽',[4,5,6,7,8],8,'bit'],['最大值 M',[1,2,3,4,6,8,10,16,32],8]],
      run(bits,max) {
        const qmax = 2**(bits-1)-1;
        const codes = m => [.44,.46].map(x=>Math.round(x/(m/qmax)));
        const gap = m => (codes(m)[1]-codes(m)[0])*m/qmax;
        return ['', [['原始差距',.02],['共享尺度',gap(max)],['分组尺度',gap(.46)]],
          '共享整数码为 ' + codes(max).join('、') + '，分组后为 ' + codes(.46).join('、') + '。差距为 0 表示打平。'];
      }
    },
    'batch-queue': {
      controls: [['请求 A 长度',[2,3,4,6,8,12,16,32],8,'token'], ['补位每轮加时',[0,.5,1,2,2.5,3,5,10],0,'ms']],
      run(n,extra) {
        // Each waiting request takes the first slot to become available.
        const slots = [n,2];
        for (const duration of [2,2]) slots[slots[0] <= slots[1] ? 0 : 1] += duration;
        const rounds = Math.max(...slots);
        const fixed = 10*(n+2), refill = rounds*(10+extra);
        return ['ms', [['固定批次',fixed],['连续补位',refill]],
          '固定批次需要 ' + (n+2) + ' 轮，连续补位需要 ' + rounds + ' 轮。' +
          (fixed===refill ? '两种方式耗时相同。' : (fixed>refill ? '连续补位' : '固定批次')+'快 '+ Math.abs(fixed-refill)+' ms。')];
      }
    },
    'deadline-audit': {
      controls: [['取消阈值',[100,120,300,500,800,1000,2000,2500],500,'ms'],['完成目标',[100,300,800,1000,2000],1000,'ms']],
      run(timeout,deadline) {
        const dist = [[120,96],[800,3],[2000,1]];
        const count = cap => dist.reduce((n,[ms,k])=>n+(ms<=cap?k:0),0);
        const ok = count(timeout), timely = count(Math.min(timeout,deadline));
        const p99 = ok ? dist.find(([ms])=>count(ms)>=Math.ceil(.99*ok))[0]+' ms' : '未定义';
        return ['%', [['成功率',ok],['按时完成率',timely],['超时率',100-ok]],
          '成功请求的 P99 为 ' + p99 + '。' + (100-ok) + ' 条超时请求未进入分位数计算。',100];
      }
    }
  };
  function element(tag, text, className) {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  for (const box of document.querySelectorAll('[data-bench]')) {
    const model = models[box.dataset.bench];
    if (!model) continue;
    const reset = element('button','恢复示例');
    reset.type = 'button';
    const head = element('div',null,'bench-heading');
    head.append(element('strong','参数实验'),reset);
    const jump = document.querySelector('.rs-jump');
    if (jump) jump.hidden = false;
    const form = element('div',null,'bench-inputs');
    const controls = model.controls.map(([name,values,initial,unit])=>{
      const label = element('label',name);
      const select = element('select');
      for (const v of values) select.add(new Option(v+(unit?' '+unit:''),v,v===initial,v===initial));
      label.append(select); form.append(label);
      return select;
    });
    const chart = element('div',null,'bench-plot'), result = element('div',null,'bench-result');
    result.setAttribute('role','status');
    const pin = element('button','设为基线');
    pin.type = 'button';
    const baseline = element('div',null,'bench-baseline');
    const legend = element('span');
    baseline.append(pin,legend);
    const selection = () => controls.map(el => Number(el.value));
    let reference;
    function render() {
      const [unit,rows,caption,max] = model.run(...selection());
      const limit = Math.max(max || 0, ...rows.map(r=>r[1]), ...(reference?.rows || []).map(r=>r[1])) || 1;
      const digits = unit === '' ? 5 : 3;
      const format = value => Number(value.toFixed(digits)) + (unit ? ' '+unit : '');
      chart.replaceChildren();
      rows.forEach(([label,value],i) => {
        const row = element('div'), bar = element('span'), fill = element('i');
        bar.setAttribute('aria-hidden','true');
        fill.style.width = (100*value/limit)+'%';
        bar.append(fill);
        row.append(element('span',label),bar,element('b',format(value)));
        if (reference) {
          const before = reference.rows[i][1], delta = Number((value-before).toFixed(digits));
          const tick = element('i',null,'bench-mark');
          tick.style.left = (100*before/limit)+'%';
          bar.append(tick);
          const diff = delta === 0 ? '无变化' : (delta > 0 ? '+' : '−') +
            (unit === '%' ? Math.abs(delta)+' 个百分点' : format(Math.abs(delta)));
          row.append(element('small','基线 '+format(before)+'　'+diff));
        }
        chart.append(row);
      });
      result.textContent = caption;
      pin.setAttribute('aria-pressed', !!reference);
      pin.textContent = reference ? '取消对照' : '设为基线';
      legend.textContent = reference ? model.controls.map(([name],i)=>name+' '+reference.inputs[i]).join(' · ') : '保存当前数值，调参后查看变化';
    }
    pin.onclick = () => {
      if (reference) reference = null;
      else {
        reference = { rows:model.run(...selection())[1] };
        reference.inputs = controls.map(el => el.selectedOptions[0].textContent);
      }
      render();
    };
    reset.onclick = () => {
      reference = null;
      controls.forEach((el,i)=>el.value=model.controls[i][2]);
      render();
    };
    form.onchange = render;
    // History traversal can restore native select values independently of the chart.
    addEventListener('pageshow', () => requestAnimationFrame(render));
    box.append(head,form,baseline,chart,result);
    render();
  }
})();
(() => {
  const finish = document.querySelector('[data-finish]');
  if (!finish) return;
  const key = 'xhd.lab.' + finish.dataset.finish;
  function paint(on) {
    finish.setAttribute('aria-pressed',on);
    finish.textContent = on ? '✓ 已完成 · 撤销' : '标记完成';
  }
  window.addEventListener('pageshow', () => {
    try { paint(localStorage.getItem(key)==='done'); } catch {}
  });
  finish.onclick = () => {
    const on = finish.getAttribute('aria-pressed') !== 'true';
    paint(on);
    try { if (on) localStorage.setItem(key,'done'); else localStorage.removeItem(key); } catch {}
  };
})();
