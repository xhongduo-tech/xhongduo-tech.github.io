"""Class-conditional mean cosine similarity after contrastive head training."""
from pathlib import Path
import json

base=Path(__file__).resolve().parents[1]
data=json.loads((base/"docs/experiments/11-2/metrics.json").read_text())
means=data["rows"]["trained"]["means"]
names="飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车".split()
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 560" role="img" '
     'aria-label="训练投影后，按图片真实类别汇总的平均余弦相似度。行为图片，列为文字，十行最大值均在对角线上。">']


def label(x,y,s,size=20):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>')


label(405,29,"列 · 文字候选",24)
label(41,66,"图像")
for i,name in enumerate(names):
    x=113+i*66
    y=100+i*44
    label(x,66,name)
    label(41,y+7,name)
    assert means[i][i]==max(means[i])
    for j,v in enumerate(means[i]):
        x=113+j*66
        css="ca" if v>=0 else "cb"
        amount=min(1,abs(v)/.65)
        out.append(f'<rect x="{x-31}" y="{y-20}" width="62" height="40" '
                   f'class="{css}" style="opacity:{amount:.3f}"/>')
        label(x,y+7,f"{v:.2f}" if abs(v)>=0.005 else "0.00",18)
label(380,548,"每行汇总同一类别的 100 张测试图，逐格取平均",21)
out.append('</svg>')
f=base/"content/book/11-2/figs/pairs.svg"
f.parent.mkdir(exist_ok=True)
f.write_text("".join(out)+"\n",encoding="utf-8")
