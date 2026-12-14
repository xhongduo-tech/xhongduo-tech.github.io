"""Regenerate the diagrams for section 1.1.2 using only the standard library."""
from math import atan2, cos, sin
from pathlib import Path
from xml.sax.saxutils import escape

DEST = Path(__file__).resolve().parents[1] / "content/book/1-1/figs"


def text(x, y, value, cls=""):
    return f'<text x="{x}" y="{y}" class="tc {cls}">{escape(str(value))}</text>'


def path(d, cls="ln"):
    return f'<path class="{cls}" d="{d}"/>'


def arrow(x, y, dx, dy, cls="va"):
    u = atan2(dy, dx)
    a, b = x+dx, y+dy
    pts = [(a-11*cos(u+t), b-11*sin(u+t)) for t in (-.44,.44)]
    return path(f"M{x} {y}L{a} {b}M{pts[0][0]:.2f} {pts[0][1]:.2f}L{a} {b} {pts[1][0]:.2f} {pts[1][1]:.2f}", cls)


def save(key, label, *steps, height=200):
    groups = ''.join(f'<g class="st" style="--i:{3*i}">{step}</g>' for i, step in enumerate(steps))
    (DEST / f"vec-{key}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{label}" '
        f'viewBox="0 0 720 {height}" data-anim="1">{groups}</svg>\n', encoding="utf-8")


def cells(cx, cy, values, cls):
    return ''.join(f'<rect x="{cx+(i-len(values)/2)*48+2}" y="{cy-19}" width="44" height="38" rx="4" class="{cls}"/>'
                   +text(cx+(i-(len(values)-1)/2)*48, cy+5, v, "tb") for i,v in enumerate(values))


def equation(key, label, first, op, second, answer):
    save(key, label, cells(130, 75, first, "cb"), text(235,80,op,"tb")+cells(340,75,second,"cw"),
         text(448,80,"=","tb")+cells(562,75,answer,"ca"), text(360,142,label,"ta"), height=165)


def diagrams():
    save("map", "相同输入，三种输出",
         text(130,48,"点积　a · b","tb")+cells(130,100,[11],"ca")+text(130,156,"一个分数"),
         text(360,48,"逐元素积　a ⊙ b","tb")+cells(360,100,[3,8],"cb")+text(360,156,"两个分量"),
         text(586,48,"外积　a bᵀ","tb")+cells(586,81,[3,4],"cw")+cells(586,122,[6,8],"cw")+text(586,170,"四种配对"))
    save("add", "首尾相接",
         arrow(100,153,200,-40,"vb")+text(215,164,"x = (5, 1)"),
         arrow(300,113,-40,-80,"vb2")+text(373,72,"Δ = (−1, 2)"),
         arrow(100,153,160,-120)+text(130,66,"x + Δ","ta"),
         cells(556,79,[4,3],"ca")+text(556,134,"(5 − 1, 1 + 2)"))
    equation("scale","负号改变方向，绝对值决定长度的倍数",[4,3],"×",[-2],[-8,-6])
    equation("products","点积还差最后一步，把这两项相加得到 11",[1,2],"⊙",[3,4],[3,8])
    save("angle","点积的符号",
         *(arrow(x,134,90,0,"vb")+arrow(x,134,dx,-85,"vb2")+text(x+16,171,t,"ta")
           for x,dx,t in [(92,65,"锐角　点积为正"),(335,0,"直角　点积为零"),(586,-65,"钝角　点积为负")]))
    save("ranking","正向拉伸可以改变点积排名",
         arrow(84,178,30,0,"vb")+text(188,182,"查询 q = (1, 0)"),
         arrow(84,150,270,-120,"vb2")+text(345,63,"B = (9, 4)"),
         arrow(84,150,60,0)+text(198,141,"A = (2, 0)","ta"),
         text(551,64,"按点积　 B 胜","tb")+text(551,90,"9 > 2")+text(551,130,"按余弦　 A 胜","ta")+text(551,156,"1 > 9 / √97"))
    save("norms","同一条路的三种长度",
         path("M90 155H250V35","vb2")+text(170,181,"沿街走　4 + 3"),
         arrow(90,155,160,-120)+text(132,76,"直线　5","ta"),
         text(515,56,"x = (4, 3)","tb")+text(515,90,"L₁ = 7")+text(515,121,"L₂ = 5")+text(515,152,"L∞ = 4"))
    save("balls","不同范数对应的单位球",
         *(path(f"M{x-85} 116h170M{x} 31v170","axis")+shape+text(x,225,title,"tb")
           for x,shape,title in [(124,path("M124 48l68 68-68 68-68-68Z","cb"),"L₁ ≤ 1"),
                (360,'<circle cx="360" cy="116" r="68" class="ca"/>',"L₂ ≤ 1"),
                (596,path("M528 48h136v136H528Z","cw"),"L∞ ≤ 1")]),height=245)
    save("corner","同一目标的两种边界解",
         path("M180 44l68 68-68 68-68-68Z","cb")+path("M94 112H286M180 30V192","axis"),
         path("M214 44L282 180","lnd")+'<circle cx="248" cy="112" r="5" class="dotc"/>'+text(180,216,"菱形　(1, 0)","ta"),
         '<circle cx="520" cy="112" r="68" class="ca"/>'+path("M433 112H620M520 30V192","axis"),
         path("M554.03 28L634.03 188","lnd")+'<circle cx="580.82" cy="81.59" r="5" class="dotc"/>'+text(510,216,"圆形　(2, 1) / √5","ta"),height=240)
    save("proj","投影与残差",
         path("M46 158H390","axis")+arrow(75,158,160,-120,"vb")+text(101,67,"x = (4, 3)"),
         arrow(75,158,160,0)+text(168,185,"投影 p = (4, 0)","ta"),
         arrow(235,158,0,-120,"vb2")+path("M221 158v-14h14","axis")+text(327,93,"残差 (0, 3)"),
         text(559,84,"x = p + r","tb")+text(559,120,"p · r = 0","ta"))
    save("residual","不同落点的距离",
         path("M64 154H437","axis")+path("M141 154L259 44L377 154","vb")+text(259,27,"原向量的端点"),
         path("M259 44V154","va")+text(259,184,"垂足","ta"),
         text(562,83,"任意其他落点","tb")+text(562,112,"距离² = 高² + 偏移²"))
    save("outer","把每个分量与另一向量逐个相乘",
         cells(245,48,[3,4,-1],"cw")+cells(115,97,[1],"cb")+cells(115,145,[2],"cb"),
         cells(245,97,[3,4,-1],"ca"),cells(245,145,[6,8,-2],"ca"),
         text(519,78,"第二行 = 2 × 第一行","tb")+text(519,118,"两行，只有一个独立方向","ta"))
    save("rank","把大矩阵的更新拆成两步",
         cells(126,68,[1,0,1],"cb")+text(126,133,"输入 x　3 维"),
         arrow(215,68,75,0,"axis")+cells(354,68,[2],"cw")+text(354,133,"vᵀx　1 个数"),
         arrow(415,68,80,0,"axis")+cells(582,68,[2,4],"ca")+text(582,133,"u(vᵀx)　2 维"),height=164)
    save("cross","叉积给出平面的法向量",
         path("M300 64l-120 53h180l120-53Z","c0")+arrow(180,117,180,0,"vb")+text(381,119,"x"),
         arrow(180,117,120,-53,"vb2")+text(317,61,"y"),
         arrow(180,117,0,-94)+text(235,32,"z = x × y","ta"),
         text(580,80,"与 x、y 都垂直","tb")+text(580,118,"交换顺序，方向反转"))
    equation("gate","关闭第一维，第二维减半，第三维保持原值",[8,-4,3],"⊙",[0,0.5,1],[0,-2,3])
    equation("sum","若再求和，三个通道就变成一个数",[0,-2,3],"·",[1,1,1],[1])


if __name__ == "__main__":
    diagrams()
