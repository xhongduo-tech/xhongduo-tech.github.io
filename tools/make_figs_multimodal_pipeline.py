#!/usr/bin/env python3
"""多模态推理的画面、语音和在线指标。运行本文件重新生成。"""

from pathlib import Path

from research_figs import Fig, arrow, bar, box, bracket, dot, grid, legend, line, rect, text

OUT = Path(__file__).resolve().parents[1] / "content/projects/topics/llm-inference/figs"


def panel(name, title, height):
    f = Fig(name, 640, height, title)
    f.add(text(18, 24, title, "tb"))
    return f


def finish(f, note):
    f.add(text(18, f.h - 14, note, "ts td"))
    f.save(OUT, anim=True)


def pts():
    f = panel("vfr-order", "同一个呈现时刻，在包序和帧序里出现的位置不同", 246)
    order = [0, 210, 40, 80, 380, 250, 340]
    frames = sorted(order)
    for i, name in enumerate(["压缩包", "解码帧"]):
        f.add(text(18, 77 + i * 111, name, "tb"))
    for i, t in enumerate(order):
        x, end = 118 + i * 78, 118 + frames.index(t) * 78
        top, bottom = ("cw", "vb2") if t in (210, 380) else ("cb", "lnd")
        f.add(box(x - 34, 54, 68, 38, str(t), top), 0)
        f.add(arrow(x, 97, end, 159, f.name, "i", bottom), 1)
        f.add(box(end - 34, 165, 68, 38, str(t), top), 2)
    finish(f, "数字是 PTS（毫秒），横向等距只表示次序。最后两帧在排空解码器时取得。")

    f = panel("vfr-age", "先禁止使用未来帧，再限制旧画面的年龄", 236)
    for n in [40, 80, 170, 210, 250]:
        x = 45 + (n - 40) * 2.6
        f.add(text(x, 62, str(n), "tb", "m"))
        f.add(line(x, 70, x, 189, "lnd"))
        if n != 170:
            f.add(dot(x, 81, "cb", 6), 0)
    f.add(bar(149, 98, 234, 34, "可复用 80 毫秒的画面", "ca"), 1)
    f.add(bar(383, 98, 104, 34, "已过期", "cw"), 2)
    f.add(bar(487, 98, 104, 34, "新画面", "cb"), 3)
    f.add(bracket(149, 383, 138, "允许保留 90 毫秒", up=False), 1)
    f.add(dot(383, 115, "ca", 4), 2)
    f.add(text(435, 182, "171 毫秒时留空", "td", "m"), 3)
    finish(f, "蓝点为画面展示时刻。这里假设已按展示顺序取得所有可用帧。")


def patches():
    f = panel("vision-patches", "两帧里的同一小块，怎样进入语言模型", 254)
    for i in range(2):
        x = 23 + i * 108
        f.add(text(x + 43, 63, f"帧 {i}", "tb", "m"))
        f.add(grid(x, 80, 2, 2, 42, 42, lambda r, c: ("cb", "cw", "cp", "ca")[2*r+c],
                   lambda r, c: "ABCD"[2*r+c]), 0)
    f.add(bracket(23, 217, 174, "每帧选取 28 × 28 像素", up=False))
    f.add(arrow(222, 123, 266, 123, f.name), 1)
    for i, cls in enumerate(["cb", "cw", "cp", "ca"]):
        f.add(box(272, 46 + i * 40, 163, 33, f"{'ABCD'[i]}    2 × 3 × 14²", cls), 1)
        f.add(arrow(439, 63 + i * 40, 484, 123, f.name), 2)
    f.add(box(490, 89, 132, 68, "1 个视觉位置", "ca", "空间合并 2 × 2"), 2)
    finish(f, "A 到 D 表示四个相邻的空间块。每一块同时包含两帧、三个通道，共 1176 个数。")

    f = panel("vision-split", "两段各三帧，为什么多出一整个时间组", 249)
    for i, (name, symbols, total) in enumerate([
        ("完整六帧", [0, 1, 2, 3, 4, 5], 693),
        ("切成 3 + 3", [0, 1, 2, 2, 3, 4, 5, 5], 924),
        ("切成 4 + 2", [0, 1, 2, 3, 4, 5], 693),
    ]):
        y = 60 + i * 55
        f.add(text(18, y + 23, name, "tb"), i)
        for j, n in enumerate(symbols):
            x = 116 + 100 * (j // 2) + 41 * (j % 2)
            cls = "c0" if j and n == symbols[j-1] else "cw" if i and j >= 4 else "cb"
            f.add(box(x, y, 39, 36, str(n), cls), i)
        if i:
            f.add(line(306, y - 6, 306, y + 42, "lnd"), i)
        f.add(text(621, y + 23, f"{total} 个位置", "tb", "e"), i)
    finish(f, "虚线是片段边界，灰块是重复的尾帧。空间网格不变，每组占 231 个视觉位置。")


def media():
    f = panel("media-tail", "帧数增加，预处理网格却没有变化", 238)
    for i, label in enumerate(["五帧补齐", "六帧齐备", "变化块数"]):
        f.add(text(18, 75 + 51 * i, label, "tb"), i)
    for j in range(3):
        x = 116 + 171 * j
        for k in range(2):
            for i in range(2):
                n = 2 * j + k + 1
                cls = "cb"
                if n == 6:
                    n = [5, 6][i]
                    cls = ["c0", "cw"][i]
                f.add(box(x + k * 73, 52 + i * 51, 70, 36, f"帧 {n}", cls), i)
        f.add(bar(x, 156, 143, 31, "64 / 64" if j == 2 else "0 / 64", "cw" if j == 2 else "ca"), 2)
    finish(f, "三组各有 8 × 8 个块。第六帧替换重复的第五帧，最后一组所有块都发生变化。")

    f = panel("media-prefix", "独立图像特征相同，语言前缀能否继续使用", 282)
    f.add(legend(19, 52, [("ca", "未改动的前缀"), ("cw", "文字变化"), ("cb", "同一幅图")], 159))
    for i, (prompt, marks, claim) in enumerate([
        ("换前文", ["cw", "cb", "c0"], "图像位置受新前文影响"),
        ("换问题", ["ca", "cb", "cw"], "图像之前的前文没变"),
    ]):
        y = 75 + i * 95
        f.add(text(18, y + 21, prompt, "tb"), i)
        for j, name in enumerate(["前置文字", "图像", "问题"]):
            x = 103 + 179 * j
            if j:
                f.add(arrow(x - 31, y + 18, x - 5, y + 18, f.name), i)
            f.add(box(x, y, 144, 36, name, marks[j]), i)
        f.add(bracket(103, 426, y + 43, claim, up=False), i)
    finish(f, "仅讨论图像编码独立于文字、语言模型遵循因果依赖的情况。")

def spatial():
    f = panel("spatial-letterbox", "同一块区域在两张坐标平面上的位置", 308)
    f.add(text(161, 57, "原图   641 × 359", "tb", "m"))
    f.add(rect(18, 82, 286, 160, "cb", 0))
    f.add(box(88, 125, 152, 59, "原始矩形", "ca", "纵向 96 至 229"), 0)
    f.add(arrow(314, 163, 374, 163, f.name), 1)
    f.add(text(344, 149, "缩放", "td", "m"), 1)
    f.add(text(344, 187, "补边", "td", "m"), 1)
    x, y = 396, 53
    f.add(text(502, 43, "画布   352 × 352", "tb", "m"))
    f.add(bar(x, y, 212, 46, "上边 77 行", "cw"), 1)
    f.add(rect(x, y + 46, 212, 119, "cb", 0), 1)
    f.add(box(x+52, y+78, 112, 44, "130 至 203", "ca", "画布纵向"), 2)
    f.add(bar(x, y+165, 212, 47, "下边 78 行", "cw"), 1)
    finish(f, "逆映射要先减实际左、上边距，再分别按 641/352 和 359/197 恢复位置。")

    f = panel("spatial-tiles", "相同物体横跨重叠切片，先把候选框移回整图", 298)
    left = 104
    for n in [0, 320, 420, 512, 540, 832]:
        x = left + n * .6
        f.add(text(x, 51 if n != 540 else 68, str(n), "ts td", "m"))
        f.add(line(x, 57 if n != 540 else 71, x, 244, "lnd"))
    for i, (offset, name) in enumerate([(0, "左片"), (320, "右片")]):
        y = 77 + i * 37
        f.add(text(18, y + 18, name, "tb"))
        f.add(bar(left + offset*.6, y, 512*.6, 26, "", "cb"), 0)
        f.add(rect(left + 252, y, [55.2, 72][i], 26, "ca", 0), 1)
    for i, length in enumerate([92, 120, 32]):
        y = 156 + i * 31
        f.add(text(18, y + 15, f"框 {i}", "tb"))
        f.add(bar(left + 252, y, length*.6, 21, "", "cw" if i == 2 else "ca"), 2)
        f.add(text(457, y + 15, f"{length} / 120", "td"), 2)
    finish(f, "纵向范围相同。第 2 号框虽然完全位于完整框内部，但交并比只有 0.267。")


def resample():
    f = panel("resample-debt", "每包 1000 个源点，各自取整的短差会累积", 264)
    for i, name in enumerate(["输入包", "逐包截断", "传递余数", "累计短差"]):
        f.add(text(18, 62 + i * 49, name, "td" if i == 0 else "tb"))
    last = 0
    for i in range(8):
        n = i + 1
        at = (n * 1000 * 16000) // 44100
        x = 111 + 64 * i
        f.add(text(x + 28, 62, f"#{n}", "td", "m"))
        f.add(box(x, 88, 56, 36, "362", "cb"), 0)
        f.add(box(x, 137, 56, 36, str(at-last), "ca" if at-last == 363 else "cb"), 1)
        f.add(text(x + 28, 209, str(at - n * 362), "tb", "m"), 2)
        last = at
    finish(f, "下排计算的是媒体时间覆盖的目标点数。真实转换器交出的数量还受滤波器缓冲影响。")

    f = panel("resample-flush", "同一秒信号，三种转换方式", 281)
    for i, cells in enumerate([
        [("连续 45 包", "cb"), ("已输出 15984", "cb"), ("尾部 16", "ca"), ("16000", "ca", "波形一致")],
        [("逐包重建", "cw", "45 包"), ("每包单独结束", "c0"), ("拼接", "cw"), ("16008", "cw", "长度改变")],
        [("逐包重建", "cw", "100 包"), ("每包 441 点", "c0"), ("拼接", "cw"), ("16000", "cw", "波形改变")],
    ]):
        y = 50 + i * 69
        for j, cell in enumerate(cells):
            x = 18 + 157 * j
            if j:
                f.add(arrow(x - 23, y + 27, x - 4, y + 27, f.name), i)
            f.add(box(x, y, 130, 54, *cell), i)
    finish(f, "输入 44.1 kHz，输出 16 kHz。参照物是同版本 PyAV 对这条信号做的整段转换。")


def spectrum():
    f = panel("stft-frontier", "同样是第 4 列，居中和左对齐读取的区间不同", 291)
    for n in range(10, 61, 10):
        x = 84 + 8.5*n
        f.add(text(x, 56, str(n), "tb" if n == 40 else "td", "m"))
        f.add(line(x, 65, x, 234, "vb" if n == 40 else "lnd"))
    f.add(text(18, 56, "毫秒", "td"))
    for i, (name, start, color) in enumerate([
        ("居中第 3 列", 20, "ca"),
        ("居中第 4 列", 30, "cw"),
        ("居中第 5 列", 40, "cw"),
        ("左对齐第 4 列", 40, "cp"),
    ]):
        y = 78 + i * 40
        f.add(text(18, y + 18, name, "tb"), i)
        f.add(bar(84 + start*8.5, y, 170, 26, "", color), i)
        if start >= 30:
            f.add(dot(466.5, y + 13, "cr"), i)
    f.add(text(418, 251, "已收至 40 毫秒", "td", "e"))
    f.add(text(466.5, 251, "脉冲 45 毫秒", "td"), 4)
    finish(f, "每格 10 毫秒，窗长 20 毫秒。第 3 列的居中窗到已收边界恰好结束。")

    f = panel("stft-packets", "保留重叠部分，五个短包也能产生四扇完整窗", 289)
    for i, (u, v) in enumerate([(0, 200), (200, 500), (500, 581), (581, 831), (831, 1000)]):
        x = 109 + u*.5
        f.add(bar(x, 62, (v-u)*.5, 28, str(v-u), "cb" if i%2 == 0 else "cp"), 0)
        f.add(line(109+v*.5, 90, 109+v*.5, 241, "lnd"), 0)
        f.add(text(109+v*.5, 53, str(v), "ts td", "m"))
    f.add(text(18, 53, "累计点数", "td"))
    f.add(text(18, 80, "包内点数", "tb"))
    for i, n in enumerate([500, 581, 831, 1000]):
        y, x = 107 + 36*i, 109 + 80*i
        f.add(text(18, y+16, f"第 {i} 帧", "tb"), i+1)
        f.add(bar(x, y, 200, 24, f"{160*i} 至 {160*i+400}", "ca"), i+1)
        f.add(bar(x+200, y, .5*(n-160*i-400), 24, "", "cw"), i+1)
    finish(f, "绿色是理论窗口，橙色是等待包尾的区间。每帧沿样本轴前进 160 点。")


def ctc():
    f = panel("ctc-seam", "空白不显示，却会决定下一个字是否重复", 241)
    for i, (symbols, result) in enumerate([("去看", "去看展"), ("去看_", "去看看展")]):
        y = 72 + 66*i
        for j, ch in enumerate(symbols+"看展"):
            x = 250 + (j-len(symbols))*63
            f.add(box(x, y, 53, 43, ch, "cw" if ch == "_" else "cb" if ch == "看" else "c0"), i)
        f.add(arrow(383, y+21, 437, y+21, f.name), i)
        f.add(box(446, y, 161, 43, result, "ca"), i)
    f.add(text(142, 54, "上一包", "td", "m"))
    f.add(text(306, 54, "下一包", "td", "m"))
    f.add(text(526, 54, "连续解码", "td", "m"))
    f.add(line(245, 58, 245, 192, "lnd"))
    finish(f, "先合并连续相同标签，再去掉空白。若先把下划线全部删掉，两条结果都会只剩一个「看」。")

    f = panel("ctc-sum", "最佳单条路径与概率最大的文本", 283)
    for x, s in [(80, "路径"), (240, "路径概率"), (495, "按文本归并")]:
        f.add(text(x, 49, s, "td", "m"))
    for i, (path, p) in enumerate([("_  _", "0.36"), ("_  看", "0.24"), ("看  _", "0.24"), ("看  看", "0.16")]):
        y = 64 + 46*i
        f.add(box(20, y, 120, 34, path, "cb" if i == 0 else "ca"), i)
        f.add(text(240, y+21, p, "tb", "m"), i)
        f.add(arrow(295, y+17, 385, 81 if i == 0 else 173, f.name), i)
    f.add(box(392, 64, 213, 34, "空文本   0.36", "cb"), 0)
    f.add(box(392, 132, 213, 82, "看   0.64", "ca", "0.24 + 0.24 + 0.16"), 3)
    finish(f, "每步空白概率为 0.6，「看」的概率为 0.4。两步内仍没有产生两个「看」的路径。")


def edits():
    f = panel("edit-prefix", "第 3 个字首次出现后，又经历了两次修改", 286)
    for x, s in [(48, "毫秒"), (235, "显示内容"), (529, "从此稳定的前缀")]:
        f.add(text(x, 52, s, "td", "m"))
    for i, (t, s, k) in enumerate([
        (100, "请", 1), (240, "请在东", 2), (360, "请在东门", 2),
        (480, "请在西门集", 2), (620, "请在东门集合", 6),
    ]):
        y = 64 + 38*i
        f.add(text(48, y+20, str(t), "tb", "m"), i)
        for j, ch in enumerate(s):
            color = "ca" if j < k else "cw" if ch == "西" else "cb"
            f.add(box(112 + 51*j, y, 46, 29, ch, color), i)
        f.add(text(529, y+20, s[:k], "tb", "m"), i)
    finish(f, "绿色表示此后没有再动过的前缀。每次判断都依赖后续事件，只能在回放时确认。")

    f = panel("edit-phase", "相同刷新周期，错字在屏幕上停留多久", 282)
    for n in [0, 200, 400, 480, 620, 760]:
        x = 131 + .61*n
        f.add(text(x, 55, str(n), "td", "m"))
        f.add(line(x, 65, x, 233, "lnd"))
    for i, (start, bounds) in enumerate([(None, (480, 620)), (0, (600, 760)), (30, None), (100, (500, 700))]):
        y = 72 + i * 44
        f.add(text(18, y+17, "上游" if i == 0 else f"起点 {start}", "tb"), i)
        f.add(line(131, y+12, 595, y+12), i)
        if bounds:
            u, v = bounds
            f.add(bar(131+.61*u, y, .61*(v-u), 24, str(v-u), "cw"), i)
        if i:
            for t in range(start, 760, 200):
                f.add(dot(131+.61*t, y+12, "cb", 4), i)
    finish(f, "单位毫秒。蓝点是定时刷新，终稿在 760 毫秒强制刷新。橙色是「西」所在区间。")


def corners():
    f = panel("causal-corners", "保留末尾两条查询，哪几个键可以参与计算", 241)
    for i, (name, offset) in enumerate([("左上对齐", 0), ("右下对齐", 3)]):
        x = 18+i*314
        f.add(text(x+166, 54, name, "tb", "m"))
        for k in range(5):
            f.add(text(x+75+k*49, 83, f"键 {k}", "ts td", "m"))
        for j in range(2):
            f.add(text(x, 118+j*43, f"行 {j+3}", "tb"))
            for k in range(5):
                f.add(rect(x+53+k*49, 95+j*43, 44, 36, "ca" if k <= j+offset else "c0"), i)
        f.add(text(x+166, 196, ["输出 2、3", "输出 5、6"][i], "tb", "m"), i)
    finish(f, "值为 2、4、6、8、10，所有合法键的分数相同。完整计算保留最后两行得到 5、6。")

    f = panel("causal-slots", "查询真实位置 3，逐个检查物理槽中存放的位置", 252)
    for i, label in enumerate(["循环排列", "静态分配"]):
        y = 65 + i*82
        f.add(text(18, y+25, label, "tb"))
        for j, t in enumerate([[4, 0, 1, 2, 3], [0, 1, 2, 3, 4, None, None]][i]):
            x = 116+j*72
            allowed = t is not None and t<=3
            f.add(text(x+32, y-8, f"槽 {j}", "ts td", "m"))
            f.add(box(x, y, 64, 43, str(t) if t is not None else "空", "ca" if allowed else "c0"), i)
    f.add(legend(116, 217, [("ca", "可见的逻辑位置"), ("c0", "未来或尚未写入")], 181))
    finish(f, "逻辑时间相同，物理列不一定相同。实际实现还要检查序列身份和窗口下界。")


def packing():
    f = panel("pack-mask", "先应用因果条件，再排除不属于自己的样本", 285)
    for i, name in enumerate(["仅因果", "因果且同段"]):
        x = 18 + 313*i
        f.add(text(x+140, 56, name, "tb", "m"))
        for j, token in enumerate([7,8,9,15,16]):
            f.add(text(x+20, 106+j*30, str(token), "ts td", "m"))
            f.add(text(x+65+j*41, 80, str(token), "ts td", "m"))
            for k in range(5):
                cls = "ca" if k<=j else "c0"
                if j>=3 and k<3:
                    cls = ["cw", "c0"][i]
                f.add(rect(x+46+k*41, 89+j*30, 38, 27, cls), i)
    finish(f, "橙色六格会让后一段读取前一段的信息。右边每段只看自己的过去和当前词元。")

    f = panel("pack-labels", "直接移位会在两个独立样本之间多出一项监督", 254)
    for i, name in enumerate(["输入", "直接移位", "忽略段首"]):
        y = 60+i*59
        f.add(text(18, y+24, name, "tb"))
        for j, val in enumerate([["7","8","9","15","16"], ["8","9","15","16","忽略"], ["8","9","忽略","16","忽略"]][i]):
            color = "cb" if i == 0 else "c0" if val == "忽略" else "cw" if i == 1 and j == 2 else "ca"
            x = 130+j*99
            f.add(box(x, y, 86, 40, val, color), i)
            if i == 0 and j:
                f.add(arrow(x+36, y+42, x-45, y+55, f.name, "w" if j == 3 else "i"), 1)
    f.add(line(420, 50, 420, 217, "lnd"))
    finish(f, "第二段的首个词元 15 不能从上一段末尾的 9 预测。保留 7 → 8、8 → 9 和 15 → 16。")


def gqa():
    f = panel("gqa-route", "四个查询头各自读到了什么值", 275)
    for i, title in enumerate(["连续分组", "交错重复"]):
        x = 18+i*310
        f.add(text(x+138, 52, title, "tb", "m"))
        for j in range(2):
            f.add(box(x+38+j*115, 68, 90, 34, f"KV {j}", ["cb","cw"][j]), i)
        for q in range(4):
            k = q//2 if i == 0 else q%2
            at = x+31+q*72
            f.add(arrow(x+83+k*115, 106, at, 165, f.name, ["b","w"][k]), i)
            f.add(box(at-30, 170, 60, 52, f"头 {q}", ["cb","cw"][k], str([4,40][k])), i)
    finish(f, "两个排列的均值同为 22，只有逐头比较才能发现中间两个值互换。")

    f = panel("gqa-strides", "连续两组各重复一次，地址偏移的差值不再恒定", 240)
    for j in range(2):
        x = 172+155*j
        f.add(box(x, 51, 141, 38, f"起点 {3*j}", ["cb","cw"][j]), 0)
        for k in range(2):
            n = j*2+k
            at = 93+151*n
            f.add(arrow(x+70, 93, at, 128, f.name), 1)
            f.add(box(at-60, 133, 120, 33, str(3*j), ["cb","cw"][j]), 1)
    for i, diff in enumerate([0, 3, 0]):
        f.add(bracket(93+i*151, 244+i*151, 173, f"差 {diff}", up=False), 2)
    finish(f, "单位为元素。二维分组可使用零步幅，重新合并为单一头维时，这次操作产生了复制。")


def forks():
    f = panel("fork-alias", "分支 B 开始之前，缓存是否仍然只含提示", 252)
    for i, label in enumerate(["同一可写对象", "独立可写尾部"]):
        y = 72+83*i
        f.add(text(18, y+24, label, "tb"))
        for j, tok in enumerate([[5,6,7,20,21,30], [5,6,7,30]][i]):
            color = "cb" if j<3 else "ca" if tok==30 else "cw"
            f.add(box(137+j*80, y, 71, 39, str(tok), color), i)
        if i==0:
            f.add(bracket(377, 528, y+46, "分支 A 的状态", up=False), 0)
    f.add(legend(141, 54, [("cb", "公共提示"), ("cw", "仅属于 A"), ("ca", "仅属于 B")], 143))
    finish(f, "B 的首个词元 30 应处在第 4 个位置。读取 A 已经改写的对象，会把它排在第 6 个位置。")

    f = panel("fork-last", "生成文字比已经计算的缓存领先一步", 266)
    for j in range(6):
        f.add(text(149+82*j, 53, f"第 {j+1} 个", "td", "m"))
    for i in range(3):
        y = 66+i*49
        f.add(text(18, y+23, f"前向 {i+1}", "tb"))
        for j in range(4+i):
            pending = j == 3+i
            label = "刚选出" if pending else "已处理"
            f.add(box(113+82*j, y, 72, 35, label, "cw" if pending else "ca"), i)
    f.add(bracket(113, 513, 207, "最后一次前向结束时，缓存覆盖五个位置", up=False), 2)
    finish(f, "本例使用三词元提示和三次常规贪心选择。新词元被选出时不会立刻自动执行下一轮前向。")




def stop():
    f = panel("stop-cross", "停止判断是否覆盖最新词元", 292)
    for i, (tokens, yes) in enumerate([
        (["a", "EN"], False), (["a", "EN", "D"], True),
        (["a", "EN", "Dxx"], True), (["a", "xENDx"], True), (["a", "END", "!"], False),
    ]):
        y = 49+i*43
        for j, token in enumerate(tokens):
            f.add(box(18+117*j, y, 108, 32, token, "cb" if j+1 == len(tokens) else "c0"), i)
        f.add(box(397, y, 211, 32, "停止" if yes else "本步不触发", "ca" if yes else "c0"), i)
    finish(f, "蓝色为最新词元。最后一行的 END 早已出现，末尾的感叹号没有参与这次匹配。")

    f = panel("stop-hold", "流式输出时，只暂存仍可能成为终止串的末尾", 234)
    f.add(box(18, 80, 153, 69, "收到「答案E」", "cb", "交付答案，留下 E"), 0)
    f.add(box(227, 46, 147, 60, "接到 N", "cb", "留下 EN"), 1)
    f.add(arrow(176, 105, 222, 76, f.name), 1)
    f.add(arrow(378, 76, 438, 76, f.name), 2)
    f.add(box(444, 46, 176, 60, "接到 D余", "cw", "终止，无新增文字"), 2)
    f.add(arrow(176, 130, 222, 164, f.name), 3)
    f.add(box(227, 134, 147, 60, "接到 X", "cb", "不匹配"), 3)
    f.add(arrow(378, 164, 438, 164, f.name), 3)
    f.add(box(444, 134, 176, 60, "交付 EX", "ca", "清空暂存区"), 3)
    finish(f, "标记为 END，不向读者交付标记本身。流正常结束时补发不完整的前缀。")


def vocab():
    f = panel("vocab-local", "片内概率最大的词元，放回完整词表后还排第一吗", 238)
    for x, s in [(90,"分片"), (313,"合法原始分数"), (549,"片内第一名")]:
        f.add(text(x, 55, s, "td", "m"))
    for i, (vals, winner) in enumerate([
        ([8,7,6,5], "0 号   64.4%"), ([1,0,-2], "4 号   70.5%"),
    ]):
        y = 69+56*i
        f.add(text(90, y+24, f"设备 {i}", "tb", "m"))
        for j,v in enumerate(vals):
            f.add(box(158+79*j, y, 72, 38, str(v), ["cb", "cw"][i] if not j else "c0"), i)
        f.add(box(483, y, 137, 38, winner, ["cb", "cw"][i]), i)
    f.add(text(18, 192, "按局部概率选出 4 号，按全局原始分数选出 0 号。", "tb"), 2)
    finish(f, "两个局部概率的分母不同。填充列已经在计算前排除。")

    f = panel("vocab-normal", "保持分片，只交换两类汇总量", 252)
    for x, s in [(80,"本地最大值"), (231,"全局最大值"), (389,"平移后指数和"), (551,"全局分母")]:
        f.add(text(x, 57, s, "td", "m"))
    for i, (peak, mass) in enumerate([("8", "1.553002"), ("1", "0.001293")]):
        y = 78+67*i
        f.add(box(18, y, 124, 44, peak, ["cb", "cw"][i]), 0)
        f.add(arrow(146, y+22, 174, 133, f.name), 1)
        f.add(arrow(289, 133, 322, y+22, f.name), 2)
        f.add(box(327, y, 124, 44, mass, ["cb", "cw"][i]), 2)
        f.add(arrow(455, y+22, 487, 133, f.name), 3)
    f.add(box(178, 106, 107, 54, "M = 8", "c0"), 1)
    f.add(box(491, 106, 122, 54, "1.554295", "ca"), 3)
    finish(f, "先归约最大值，再按相同基准计算各自的指数和，最后做求和归约。")


def pooling():
    f = panel("pool-double", "右侧三个填充位置，要检查两次", 235)
    for i,name in enumerate(["输入编号", "注意力的键", "参与池化"]):
        y = 51+i*52
        f.add(text(18, y+24, name, "tb"))
        for j,v in enumerate([1,10,2,0,0,0]):
            s = str(v) if not i else ("有效" if v else "排除")
            cls = "c0" if not v else "cb" if not i else "ca"
            f.add(box(132+82*j, y, 76, 37, s, cls), i)
    finish(f, "只屏蔽填充键，不会保证填充行的输出向量为零。句向量平均时要用有效数量作分母。")

    f = panel("pool-rank", "同一批文档，用方向与内积会得到不同排序", 288)
    f.add(arrow(67, 224, 312, 224, f.name))
    f.add(arrow(67, 224, 67, 46, f.name))
    for i, (x,y,name,kind,cls) in enumerate([
        (119,224,"A", "b", "vb"), (275,68,"B","a","va"), (93,172,"混入填充的 A","w","vb2"),
    ]):
        f.add(arrow(67,224,x,y,f.name,kind,cls), i)
        f.add(text(x+8, y-6, name, "tb"), i)
    f.add(text(309,244,"查询方向", "td","e"))
    for x,s in [(403,"向量"),(493,"内积"),(574,"余弦")]:
        f.add(text(x, 65, s, "td", "m"))
    for i, (tag, a, b) in enumerate([("A","1","1"), ("B","4","0.8"), ("受影响 A","0.5","0.447")]):
        y = 82+i*51
        f.add(text(403, y+21,tag,"tb","m"), i)
        for j,v in enumerate([a,b]):
            f.add(box(459+81*j,y,68,34,v,"cw" if i==2 else "cb"), i)
    finish(f, "A 为 (1,0)，B 为 (4,3)，混入填充后 A 变为 (0.5,1)。所有分数都用查询 (1,0) 计算。")


def capacity():
    f = panel("capacity-rows", "每个专家最多接收两个词元，先到的选择先占位置", 269)
    for x,label in [(39,"身份"),(141,"分数"),(268,"首选"),(410,"累计需求"),(554,"派发掩码")]:
        f.add(text(x, 54, label, "td","m"))
    for i, (x,y,p,c,m) in enumerate([
        (1,0,0,"1, 0","1, 0"), (2,0,0,"2, 0","1, 0"),
        (8,0,0,"3, 0","0, 0"), (0,3,1,"3, 1","0, 1"),
    ]):
        r = 67+i*43
        f.add(text(39,r+21,"ABCD"[i],"tb","m"), i)
        f.add(box(82,r,118,33,f"({x}, {y})","cb"),i)
        f.add(text(268,r+21,f"专家 {p}","tb","m"),i)
        f.add(box(355,r,110,33,c,"cw" if i==2 else "c0"),i)
        f.add(box(499,r,110,33,m,"cw" if i==2 else "ca"),i)
    finish(f, "C 的偏好最明确，但专家 0 已满。D 被专家 1 接纳，因为它不与前三个词元竞争同一份容量。")

    f = panel("capacity-mask", "只保留最大值的下标，会丢掉未接纳的证据", 242)
    for x,label in [(92,"派发掩码"),(253,"最大下标"),(403,"接纳数"),(553,"实际去向")]:
        f.add(text(x, 57, label, "td","m"))
    for i,(m, idx, n, name) in enumerate([("1, 0",0,1,"专家 0"),("0, 0",0,0,"无"),("0, 1",1,1,"专家 1")]):
        y = 72+i*47
        f.add(box(27,y,130,35,m,"cb" if n else "cw"),i)
        f.add(text(253,y+22,str(idx),"tb","m"),i)
        f.add(text(403,y+22,str(n),"tb","m"),i)
        f.add(box(488,y,130,35,name,"ca" if n else "cw"),i)
    finish(f, "首选、实际接纳和收到输入后完成计算，分别保留计数。")


if __name__ == "__main__":
    for build in (pts, patches, media, spatial, resample, spectrum, ctc, edits, corners, packing, gqa, forks, stop, vocab, pooling, capacity):
        build()
