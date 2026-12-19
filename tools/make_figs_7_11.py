"""7.11 互连路径、7.11 物理计数及 9.11 请求流。"""
from pathlib import Path
from make_figs_1_1 import svg, line, rect


def label(x, y, msg, size=23):
    return f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{msg}</text>'


def tile(x, y, w, title, cls):
    return rect(x, y, w, 62, cls, 10) + label(x + w/2, y + 39, title)


def save(name, title, parts, h, chapter="7-11"):
    out = Path(__file__).resolve().parents[1] / "content/book" / chapter / "figs"
    out.mkdir(exist_ok=True, parents=True)
    (out / (name + ".svg")).write_text(svg(name, 760, h, "".join(parts), title)
        .replace("<svg ", '<svg style="min-width:0" ', 1))


def paths():
    for name, title, labels, chapter in [
        ("serverpath", "从主机到本地设备，再选择通信路径",
         ["NVMe 盘", "主机内存", "设备 HBM", "域内互连", "网卡与交换机", "同域设备", "跨域设备"], "7-11"),
        ("deepflow", "图文请求的处理与可复用状态的两条来源",
         ["图片编码 E", "读入提示 P", "逐步生成 D", "块缓存", "滑窗状态", "存储集群", "主机内存"], "9-11")]:
        b = []
        for i,x in enumerate([20,280,540]):
            b.append(tile(x,22,200,labels[i],"cb" if i<2 else "ca"))
            if i:
                b.append(line(x-60,53,x-7,53,"ln","ah-i-"+name))
        for i,x in enumerate([70,420]):
            mid = 380 if chapter=="9-11" else 640
            x0 = x+135
            b.append(f'<path class="ln" d="M{mid} 84V130H{x0}V171"/>')
            b.append(tile(x,171,270,labels[3+i],["cw","cp"][i]))
            b.append(line(x0,233,x0,289))
            b.append(tile(x,289,270,labels[5+i],"c0"))
        save(name,title,b,370,chapter)


def domains():
    b = []
    for top, name, desc, n in [(10,"GB300 NVL72","18 个计算托盘  ·  9 个交换托盘",18),
                              (230,"Atlas 900 A3","12 个计算柜  ·  4 个总线设备柜",12)]:
        b.extend([rect(12,top,736,202,"ca",14),label(380,top+39,name,26)])
        for i in range(n):
            b.append(rect(36+688*i/n, top+60,688/n-6,42,"cb"))
        for i in range(n//(2 if n==18 else 3)):
            w=688/(9 if n==18 else 4)
            b.append(rect(36+i*w,top+112,w-6,26,"cp"))
        b.append(label(380,top+178,desc))
    save("domain","计数示意，两个例子分别以托盘和机柜为单位",b,447)


if __name__ == "__main__":
    paths()
    domains()
