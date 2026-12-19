"""python3 tools/make_figs_8_6.py 根据观察卷记录画两条奖励曲线。"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'docs/experiments/8-6/trace.json').read_text())
OUT=ROOT/'content/book/8-6/figs'
OUT.mkdir(exist_ok=True)


def line_text(x,y,s,size=21):
    return f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>'


def figure():
    parts=['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="三种子观察卷逐步结果。两组正确率都上升，平均长度一升一降。" viewBox="0 0 740 520" style="min-width:0">']
    for x,c,txt,dash in [(128,'--blue','只看总分','9 5'),(410,'--acc','加考明细','none')]:
        parts.append(f'<path d="M{x} 26h52" style="fill:none;stroke:var({c});stroke-width:4;stroke-dasharray:{dash}"/>')
        parts.append(line_text(x+120,33,txt,23))
    for y0,k,scale,low,high,ticks,title in [
            (89,'correct',100,20,45,[20,30,40],'最终数字答对率（%）'),
            (320,'length_sum',1,4,7,[4,5,6,7],'平均输出长度（符号，含结束）')]:
        def ypos(v):
            return round(y0+140*(high-v)/(high-low),2)
        def xpos(i):
            return 66+70*i
        parts.append(line_text(369,y0-18,title,23))
        for t in ticks:
            h=ypos(t)
            parts.append(f'<path d="M65 {h}H630" class="lnd"/>')
            parts.append(line_text(36,h+7,t))
        for mode,color,dash in [('outcome','--blue','9 5'),('work','--acc','none')]:
            seq=[r['history'] for r in DATA['runs'] if r['mode']==mode]
            values=[sum(v[k] for v in step)*scale/sum(v['n'] for v in step) for step in zip(*seq)]
            coords=' '.join(f'{xpos(i)},{ypos(v)}' for i,v in enumerate(values))
            parts.append(f'<polyline points="{coords}" style="fill:none;stroke:var({color});stroke-width:4;stroke-dasharray:{dash}"/>')
            for i,v in enumerate(values):
                parts.append(f'<circle cx="{xpos(i)}" cy="{ypos(v)}" r="4.8" style="fill:var({color})"/>')
            parts.append(line_text(679,ypos(values[-1])+7,f'{values[-1]:.2f}'))
        for i in range(0,9,2):
            parts.append(line_text(xpos(i),y0+167,i*20))
    parts.append(line_text(366,516,'已采样的训练批次'))
    parts.append('</svg>')
    return ''.join(parts)


if __name__=='__main__':
    (OUT/'trace.svg').write_text(figure()+'\n')
