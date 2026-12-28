#!/usr/bin/env python3
"""算力服务器的分布式训练与设备诊断配图。运行本文件重新生成。"""

from pathlib import Path

from research_figs import Fig, arrow, bar, box, bracket, dot, legend, line, rect, text

OUT = Path(__file__).resolve().parents[1] / "content/projects/topics/ai-servers/figs"


def panel(name, title, height):
    f = Fig(name, 640, height, title)
    f.add(text(18, 24, title, "tb"))
    return f


def finish(f, note):
    f.add(text(18, f.h - 14, note, "ts td"))
    f.save(OUT, anim=True)


def labels(f, positions, names, y=52):
    for x, label in zip(positions, names, strict=True):
        f.add(text(x, y, label, "td", "m"))


def chain(f, y, cells, step, width=134, x=18, gap=22, height=48):
    for i, cell in enumerate(cells):
        if i:
            f.add(arrow(x - gap + 4, y + height / 2, x - 4, y + height / 2, f.name), step)
        f.add(box(x, y, width, height, *cell), step)
        x += width + gap


def order():
    f = panel("order-crossed", "同形同类型的两次求和，按调用顺序配对", 268)
    labels(f, [114, 320, 526], ["进程 0", "通信库看到的数", "进程 1"])
    for i, (left, right, total) in enumerate([
        ("词元  10", "损失  200", "10 + 200 = 210"),
        ("损失  100", "词元  20", "100 + 20 = 120"),
    ]):
        y = 65 + i * 60
        f.add(box(26, y, 176, 42, left, ["cb", "cw"][i]), i)
        f.add(box(438, y, 176, 42, right, ["cw", "cb"][i]), i)
        for x, end in [(206, 230), (434, 410)]:
            f.add(arrow(x, y + 21, end, y + 21, f.name), i)
        f.add(box(234, y, 172, 42, total, "c0"), i)
    f.add(box(26, 187, 176, 38, "120 / 210 = 0.5714", "cr"), 2)
    f.add(box(438, 187, 176, 38, "210 / 120 = 1.75", "cr"), 2)
    f.add(text(320, 210, "参考值  300 / 30 = 10", "ta", "m"), 2)
    finish(f, "只检查形状和值的总和，看不到两个本地字段的次序冲突。")

    f = panel("order-timeline", "超时发生时，先找所有参与者都越过的最后一个边界", 252)
    xs = [174, 324, 474, 590]
    labels(f, xs, ["主机到场", "发起通信", "观测完成", "消费结果"])
    for x in xs:
        f.add(line(x, 62, x, 196, "lnd"))
    for i, (name, n, lab) in enumerate([
        ("进程 0", 2, "在等"),
        ("进程 1", 1, "到场后没有发起记录"),
        ("进程 2", 2, "在等"),
    ]):
        y = 79 + i * 50
        f.add(text(18, y + 4, name, "tb"))
        f.add(line(98, y, xs[n - 1], y, "vb" if n == 2 else "vb2"), i)
        for x in xs[:n]:
            f.add(dot(x, y), i)
        f.add(text(xs[n - 1] + 16, y - 7, lab, "ts td"), i)
    f.add(bracket(xs[0], xs[1], 202, "下一轮缩小到这一段", up=False), 3)
    finish(f, "示意图按逻辑阶段排列。主机到场、调用返回、设备完成是不同事件。")


def amp():
    f = panel("amp-order", "同一份放大八倍的梯度，阈值 2 应放在哪里", 244)
    f.add(box(18, 46, 128, 136, "两卡平均", "cb", "(12 + 28) / 2"), 0)
    f.add(text(82, 156, "20", "tb", "m"), 0)
    for i, cells in enumerate([
        [("先除以 8", "c0", "得到 2.5"), ("再裁剪", "ca", "上限 2"), ("权重 −2", "ca")],
        [("先裁剪", "cw", "上限 2"), ("再除以 8", "c0", "得到 0.25"), ("权重 −0.25", "cr")],
    ]):
        y = 46 + 78 * i
        f.add(arrow(149, y + 29, 188, y + 29, f.name, "i", "lnd"), i)
        chain(f, y, cells, i, width=128, x=192, gap=23, height=58)
    f.add(text(18, 205, "初值 0，学习率 1，无动量。两条路径都没有超过阈值。", "td"), 2)
    finish(f, "阈值描述还原后的梯度。若提前裁剪，实际允许的上限跟着缩放器变化。")

    f = panel("amp-split", "归约相同，还原不同", 278)
    for i, (title, g1, scale, avg, result) in enumerate([
        ("同一因子", 28, 8, 20, "2.5 和 2.5"),
        ("因子不同", 56, 16, 34, "4.25 和 2.125"),
    ]):
        y = 62 + i * 110
        f.add(text(18, y - 10, title, "tb"), i)
        for j, (s, g) in enumerate([(8, 12), (scale, g1)]):
            f.add(box(18, y + 36 * j, 126, 30, f"{[1.5, 3.5][j]} × {s} = {g}", "cb" if s == 8 else "cw"), i)
            f.add(arrow(148, y + 15 + 36 * j, 194, y + 32, f.name), i)
        f.add(box(198, y, 122, 66, f"平均值 {avg}", "c0"), i)
        f.add(arrow(324, y + 33, 366, y + 33, f.name), i)
        f.add(box(370, y, 248, 66, result, "ca" if scale == 8 else "cr", f"分别除以 8 和 {scale}"), i)
    finish(f, "这组对照关闭了裁剪。第二行中样本的相对权重已经在平均之前改变。")


def join():
    f = panel("join-tail", "提前读完数据的进程仍会配合 DDP 通信", 260)
    labels(f, [172, 324, 476], ["更新 1", "更新 2", "退出 join"])
    for i, second in enumerate([("计算与更新", "cb", "本地梯度 4"), ("只配合通信", "cw", "不更新动量")]):
        y = 66 + 82 * i
        f.add(text(16, y + 34, f"进程 {i}", "tb"))
        chain(f, y, [(f"本地梯度 {2 + 2*i}", "cb", "平均梯度 3"), second, ("权重 −6.5", "ca", f"动量 {3.5 - .5*i:g}")],
              i, width=126, x=109, gap=26, height=60)
    f.add(arrow(542, 96, 582, 96, f.name) + line(582, 96, 582, 178), 2)
    f.add(arrow(582, 178, 542, 178, f.name), 2)
    f.add(text(592, 141, "模型", "ts td"), 2)
    finish(f, "本例按初始进程数除。普通 SGD 的动量在优化器中，由各进程持有。")

    f = panel("join-probe", "多走一步，零梯度也能移动参数", 262)
    xs = [120, 310, 516]
    labels(f, xs, ["探针之前", "旧动量乘 0.5", "探针之后"])
    f.add(box(28, 88, 184, 82, "两边权重 −6.5", "cb"), 0)
    for i, (old, update, end) in enumerate([(3.5, 1.75, -8.25), (3, 1.5, -8)]):
        y = 68 + 76 * i
        f.add(arrow(216, 129, 245, y + 24, f.name), i)
        f.add(box(249, y, 122, 48, f"{old} → {update}", "cw"), i)
        f.add(arrow(375, y + 24, 430, y + 24, f.name), i)
        f.add(box(434, y, 164, 48, f"进程 {i}   {end}", "cr"), i)
    f.add(text(320, 222, "仅在这个实验里把第二份旧动量也改成 3.5，结果都回到 −8.25。", "ta", "m"), 2)
    finish(f, "输入为零且执行反向，产生数值为零的梯度张量。没有梯度时不一定会发生同样的更新。")


def workers():
    f = panel("workers-ownership", "先分训练进程，再分各自的加载者", 308)
    colors = ["cb", "ca", "cw", "cp"]
    for j, (rank, wid) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        y = 54 + j * 52
        f.add(text(18, y + 20, f"rank {rank}", "tb"))
        f.add(text(88, y + 20, f"加载者 {wid}", "td"), j)
        base = rank + 2 * wid
        for k, idx in enumerate(range(base, 23, 4)):
            f.add(box(178 + k * 54, y, 45, 34, str(idx), colors[j]), j)
        f.add(text(536, y + 20, f"{base} + 4k", "tb"), j)
    f.add(line(16, 147, 616, 147, "lnd"), 2)
    finish(f, "每个编号只出现一次。工作进程数改变时，先保持训练进程的划分规则不变。")

    f = panel("workers-tail", "23 条数据，按 4 条组批", 294)
    for j, n in enumerate([6, 6, 6, 5]):
        y = 44 + 41 * j
        f.add(text(18, y + 18, f"迭代器 {j}", "td"))
        for k in range(n):
            cls = "cb" if k < 4 else "cw ghost"
            f.add(box(136 + 42 * k, y, 35, 27, str(j + 4 * k), cls), j)
        f.add(text(423, y + 19, f"保留 4，丢 {n-4}", "tb"), j)
    f.add(text(18, 244, "统一组批", "td"), 4)
    for j in range(23):
        f.add(rect(136 + j * 13 + (j // 4) * 4, 226, 10, 24, "ca" if j < 20 else "cw ghost", 2), 4)
    f.add(text(484, 244, "保留 20，丢 3", "ta"), 4)
    finish(f, "上半部分按编号余数排列四个独立迭代器。分开丢尾比集中丢尾少保留一批。")



def storage():
    f = panel("storage-views", "同一份存储，两个起点", 274)
    f.add(rect(35, 65, 570, 24, "c0"), 0)
    f.add(text(36, 54, "0", "td"), 0)
    f.add(text(605, 54, "262144 个 float32", "td", "e"), 0)
    f.add(line(36, 62, 36, 91, "vb"), 1)
    f.add(line(36, 92, 128, 128, "lnd") + line(37, 92, 602, 128, "lnd"), 1)
    x = [128, 286, 444, 602]
    labels(f, x, ["512", "640", "768", "896"], 148)
    for i in range(2):
        y = 158 + 36 * i
        f.add(text(18, y + 18, f"切片 {i+1}", "td"), i+1)
        f.add(bar(x[i], y, 316, 26, "256 个元素", "cb" if i == 0 else "ca"), i+1)
    for z in x:
        f.add(line(z, 153, z, 225, "lnd"), 2)
    finish(f, "原始存储 1 MiB。放大后看见重叠的 128 个元素，两个切片逻辑大小合计 2 KiB。")

    f = panel("storage-live", "预取队列之外，谁还握着上一批", 272)
    legend_items = [("cb", "完成待取"), ("cw", "消费端持有")]
    f.add(legend(18, 51, legend_items, 136), 0)
    for i, (ready, held) in enumerate([(2, 1), (4, 0), (4, 1)]):
        y = 78 + i * 54
        f.add(text(18, y + 21, f"{ready} + {held} 批", "tb"), i)
        for j in range(ready + held):
            f.add(box(119 + 79 * j, y, 72, 34, "16 MiB", "cb" if j < ready else "cw"), i)
        f.add(text(540, y + 22, f"{16*(ready+held)} MiB", "tb" if i < 2 else "tdg"), i)
    f.add(line(431, 68, 431, 229, "lnd"), 2)
    f.add(text(431, 55, "假设上限 64 MiB", "tb", "m"), 2)
    finish(f, "假设各批底层存储彼此独立。这里只算净容量，实际分配还要留出余量。")


def aer():
    f = panel("aer-path", "向卡写入数据时，沿路径逐段核对协商值", 280)
    for x, name, sub in [(18, "主机内存", "数据源"), (187, "根端口", "汇总错误消息"), (356, "交换芯片", "共享上行")]:
        f.add(box(x, 65, 114, 62, name, "cb", sub), 0)
    f.add(arrow(136, 96, 183, 96, f.name), 0)
    f.add(arrow(305, 96, 352, 96, f.name, "w", "vb2"), 1)
    f.add(text(329, 80, "×8", "tb", "m"), 1)
    for i in range(2):
        y = 55 + 101 * i
        f.add(box(532, y, 90, 60, f"卡 {i}", "ca", "端点计数"), 1)
        f.add(arrow(475, 96, 527, y+30, f.name), 1)
        f.add(text(502, 77 + i*96, "×16", "tb", "m"), 1)
    f.add(text(18, 171, "一条 ×8 上行，两条 ×16 下行", "tb"), 2)
    f.add(text(18, 198, "根端口统计的是整个层级报给它的消息。", "td"), 2)
    f.add(text(18, 222, "不能把根端口与端点计数直接相加。", "td"), 2)
    finish(f, "示例拓扑。卡与卡直接互传时，实际经过的链路可能与主机到设备不同。")

    f = panel("aer-controls", "同为约 27 GB/s，上界占比可以相差一倍", 310)
    f.add(legend(18, 51, [("c0", "编码后上界"), ("cb", "应用吞吐")], 140), 0)
    labels(f, [472, 576], ["占比", "消息 / TiB"], 51)
    for i, (width, runs, seconds, msgs) in enumerate([(16, 100, 8, 3), (8, 100, 15.9, 3),
                                                       (16, 10, 1.6, 3), (16, 100, 16, 0)]):
        y = 70 + i * 50
        cap = 32 * width * 128 / 130 / 8
        rate = runs * 4 * 2**30 / seconds / 1e9
        f.add(text(18, y+20, f"{'ABCD'[i]}  ×{width}", "tb"))
        f.add(rect(90, y, cap * 5.2, 31, "c0"), i)
        f.add(bar(90, y, rate * 5.2, 31, f"{rate:.2f}", "cb"), i)
        f.add(text(472, y+20, f"{rate/cap:.1%}", "tb", "m"), i)
        f.add(text(576, y+20, f"{msgs*256/runs:.2f}", "td", "m"), i)
    finish(f, "每批 4 GiB。C 只测 10 批，其他各测 100 批。消息按应用传输量归一化。")


def rdma():
    f = panel("rdma-units", "将 port_xmit_data 的增量还原为单向数据速率", 226)
    f.add(box(18, 56, 154, 116, "增量 25 亿", "cb", "间隔 250 ms"), 0)
    for i, (scale, amount, rate) in enumerate([("× 4 字节", "10 GB", "40 GB/s"), ("误作字节", "2.5 GB", "10 GB/s")]):
        y = 56 + 68 * i
        f.add(arrow(176, y + 24, 208, y + 24, f.name), i)
        chain(f, y, [(scale, "c0"), (amount, "c0"), (rate, "ca" if i == 0 else "cr")],
              i, x=212, width=120, gap=24)
    finish(f, "上述单位适用于指定 RDMA 端口数据字段。已经按字节报告的其他计数无需再乘 4。")

    f = panel("rdma-overlap", "两个优先级都可能暂停，累计值无法还原重叠", 314)
    for tick in range(0, 251, 50):
        x = 122 + tick * 1.52
        f.add(line(x, 65, x, 265, "lnd"))
        f.add(text(x, 56, str(tick), "ts td", "m"))
    f.add(text(18, 56, "时间 / ms", "td"))
    f.add(text(572, 56, "并集 / 交集", "ts tb", "m"))
    for i, start in enumerate([20, 80, 120]):
        y = 72 + i * 71
        shared = max(0, min(120, start+80) - start)
        f.add(text(18, y + 16, "优先级 3", "td") + text(18, y+42, "优先级 4", "td"))
        f.add(bar(122, y, 120 * 1.52, 21, "120 ms", "cb"), i)
        f.add(bar(122 + start * 1.52, y+26, 80 * 1.52, 21, "80 ms", "cw"), i)
        f.add(text(572, y+27, f"{200-shared} / {shared}", "tb", "m"), i)
    finish(f, "并集是至少一类暂停的时间，交集是两类都暂停的时间。两者均不直接等于应用损失。")


def publish():
    f = panel("publish-stages", "在指针替换前后退出，恢复工具看到什么", 254)
    chain(f, 54, [
        ("写分片", "cb", "模型、优化器"),
        ("索引与指针", "cb", "临时名字"),
        ("替换指针", "cw", "新名字可见"),
        ("同步父目录", "ca", "返回成功"),
    ], 0, height=58)
    for x, w, name, color in [(18, 290, "仍指向 g1", "cb"), (330, 290, "已经指向 g2", "ca")]:
        f.add(box(x, 145, w, 48, name, color), 1)
    f.add(line(319, 44, 319, 205, "lnd"), 1)
    f.add(text(320, 218, "两个区域分别表示同一操作系统中重新打开 current 的结果。", "td", "m"), 2)
    finish(f, "这里验证的是进程中止。突然断电时，持久化边界需要存储系统另行保证。")

    f = panel("publish-readers", "同一次恢复，current 应读取几次", 254)
    labels(f, [232, 384, 536], ["模型", "优化器", "数据游标"])
    for i, ids in enumerate([("g1", "g2", "g2"), ("g1", "g1", "g1")]):
        y = 66 + i * 81
        f.add(text(18, y+30, ["逐次查指针", "起点固定代次"][i], "tb"), i)
        for j, gen in enumerate(ids):
            f.add(box(176+j*152, y, 112, 50, gen, "ca" if gen == "g1" else "cw"), i)
    f.add(line(308, 40, 308, 202, "lnd"), 2)
    f.add(text(308, 218, "在此发布 g2", "tb", "m"), 2)
    finish(f, "固定旧代后，清理任务也要等读者完成。单个名字的原子替换无法替代整次读取的一致性。")


def denominator():
    f = panel("denom-batches", "每个微批三个位置，有效标签却从一到三不等", 239)
    labels(f, [208, 423, 564], ["微批 1", "微批 2", "有效标签"])
    for i, (a, b) in enumerate([("0··", "00·"), ("111", "111")]):
        y = 68+55*i
        f.add(text(18, y+23, f"进程 {i}", "tb"), i)
        for k, data in enumerate((a, b)):
            for j, ch in enumerate(data):
                cls = {"·": "c0", "1": "cw", "0": "cb"}[ch]
                f.add(box(109+k*215+j*66, y, 61, 37, ch, cls), i)
        f.add(text(564, y+23, str(3+i*3), "tb", "m"), i)
    f.add(text(18, 192, "微批等权    0.5 对 0.5", "td"), 2)
    f.add(text(322, 192, "有效词元等权    1/3 对 2/3", "tb"), 2)
    finish(f, "灰格代表忽略位置。每个微批平均后给相同系数，三个 0 与六个 1 贡献的梯度恰好抵消。")

    f = panel("denom-sync", "分母在整轮更新内统一，归约的平均只抵消一次", 232)
    labels(f, [74, 215, 374, 555], ["本地有效数", "全局有效数", "反向的局部梯度", "默认 DDP 平均"])
    for i, (count, desc, v) in enumerate([(3, "−1.5 × 2 / 9", "−1/3"), (6, "3 × 2 / 9", "2/3")]):
        y = 69 + 67*i
        f.add(box(18, y, 112, 49, str(count), ["cb", "cw"][i]), i)
        f.add(arrow(134, y+24, 159, 126, f.name), 1)
        f.add(arrow(271, 126, 296, y+24, f.name), 2)
        f.add(box(300, y, 149, 49, desc, ["cb", "cw"][i], v), 2)
        f.add(arrow(453, y+24, 487, 126, f.name), 3)
    f.add(box(163, 101, 104, 50, "9", "c0"), 1)
    f.add(box(491, 101, 126, 50, "1/6", "ca"), 3)
    finish(f, "只含两个进程的固定数据并行组。类别加权时把有效数量换成有效标签权重之和。")


def unused():
    f = panel("unused-local", "本地没有用到 b，与所有进程都没用到 b", 230)
    labels(f, [178, 342, 535], ["进程 0", "进程 1", "同步后的 b 梯度"])
    for i, (zero, one, outcome) in enumerate([
        (("走 a", "c0", "未用 b"), ("走 b", "cb", "本地导数 4"), ("2", "ca", "两边相同")),
        (("走 a", "c0", "未用 b"), ("走 a", "c0", "未用 b"), ("空值或零", "cw", "取决于如何清理")),
    ]):
        y = 68+i*68
        f.add(text(18, y+30, f"第 {i+1} 轮", "tb"))
        f.add(box(108, y, 140, 53, *zero), i)
        f.add(box(272, y, 140, 53, *one), i)
        f.add(arrow(416, y+26, 441, y+26, f.name), i)
        f.add(box(445, y, 175, 53, *outcome), i)
    finish(f, "若本地未参加，其他进程仍可能为这个参数提供梯度。")

    f = panel("unused-step", "第二轮开始时，清空引用与原地清零产生分歧", 236)
    f.add(box(18, 55, 141, 127, "首轮结束", "cb", "权重 0.78"), 0)
    f.add(text(88, 158, "动量 2.2", "td", "m"), 0)
    for i, (label, action, outcome) in enumerate([
        ("梯度为空", "跳过", ("权重 0.78", "ca", "动量 2.2")),
        ("梯度为 0", "衰减和动量", ("权重 0.6544", "cw", "动量 1.256")),
    ]):
        y = 56+i*72
        f.add(arrow(164, 118, 194, y+27, f.name), i)
        chain(f, y, [(label, "c0"), (action, "cb"), outcome], i, width=126, x=199, height=54)
    finish(f, "学习率 0.1，动量系数 0.5，权重衰减 0.2。两条路径都没有来自第二批数据的新梯度。")


def exchange():
    f = panel("exchange-count", "每个接收端需要从发送矩阵读一列", 265)
    for i, title in enumerate(["发送分段", "接收分段"]):
        x = 17 + i*336
        f.add(text(x+135, 54, title, "tb", "m"))
        for j in range(2):
            f.add(text(x+130+j*91, 81, f"{['到', '从'][i]} {j}", "td", "m"))
            f.add(text(x, 118+j*56, f"进程 {j}", "tb"))
        for r in range(2):
            for c in range(2):
                a, b = (r, c) if i == 0 else (c, r)
                label = [[1, 3], [2, 1]][a][b]
                cls = "c0" if a == b else "cb" if a == 0 else "cw"
                f.add(box(x+88+91*c, 91+56*r, 84, 46, str(label), cls), i)
    f.add(arrow(290, 143, 337, 143, f.name), 1)
    finish(f, "对角线是本地片段。蓝色三行从 0 发到 1，橙色两行从 1 发到 0。")

    f = panel("exchange-return", "进程 1 的返回结果按原始行号写回", 258)
    xs = [76, 246, 410, 569]
    labels(f, xs, ["原始输入", "按专家打包", "原路返回", "恢复顺序"])
    for i, order in enumerate([[0, 1, 2], [0, 2, 1], [0, 2, 1], [0, 1, 2]]):
        for j, n in enumerate(order):
            y = 68 + j*48
            if i:
                idx = ([[0, 1, 2], [0, 2, 1], [0, 2, 1]][i-1]).index(n)
                f.add(arrow(xs[i-1]+54, 87+idx*48, xs[i]-54, y+19, f.name), i)
            value = (20+n)*(2 if i >= 2 and n == 1 else 1)
            f.add(box(xs[i]-50, y, 100, 38, str(value), "cw" if n == 1 else "cb"), i)
    finish(f, "橙色行发给专家 1，结果乘 2。专家 0 原样返回另两行。")


def recompute():
    f = panel("recompute-mask", "相同的随机种子，只保证每次试验从同一处开始", 232)
    for i, (label, data, note) in enumerate([
        ("前向", "200220", "损失已产生"),
        ("保存后恢复", "200220", "重新得到原掩码"),
        ("继续取随机数", "020222", "掩码可能不同"),
    ]):
        y = 52+i*50
        f.add(text(18, y+23, label, "tb"), i)
        for j, n in enumerate(data):
            cls = "cw" if n != "200220"[j] else "ca" if n == "2" else "c0"
            f.add(box(138+j*54, y, 47, 36, n, cls), i)
        f.add(text(482, y+23, note, "td"), i)
    finish(f, "格子为门控原理示意。前向一致，还要比较反向实际使用的掩码和梯度。")

    f = panel("recompute-mixed", "可变比例让反向混用两次计算的中间值", 254)
    for i, (name, cells) in enumerate([
        ("前向", [("输入 3", "cb"), ("乘 2 得 6", "cb"), ("平方得 36", "ca")]),
        ("重算", [("输入 3", "cb"), ("乘 5 得 15", "cw"), ("恢复中间值 15", "cw")]),
        ("反向", [("取回 15", "cw"), ("2 × 15 = 30", "cw"), ("30 × 2 = 60", "cr")]),
    ]):
        y = 49+58*i
        f.add(text(18, y+25, name, "tb"))
        chain(f, y, cells, i, x=106, width=151, gap=30, height=42)
    finish(f, "平方的反向拿到 15，原图的乘法仍用系数 2。正确梯度应为 2 × 6 × 2 = 24。")




def descriptors():
    f = panel("fd-table", "软限制 16，对应新描述符编号 0 至 15", 226)
    for i, state in enumerate(["持有 13 份", "归还一份", "再次获得"]):
        y = 48+i*50
        f.add(text(18, y+20, state, "tb"), i)
        for j in range(16):
            cls = "c0" if j < 3 else ["cb", "c0", "ca"][i] if j == 15 else "cb"
            label = "" if j == 15 and i == 1 else str(j)
            f.add(box(119+j*31, y, 28, 33, label, cls), i)
    finish(f, "编号 0、1、2 为本机子进程的标准输入、输出与错误流。绿色是重新取得的 15 号位置。")

    f = panel("fd-window", "把第二批起点推迟四格，峰值从 68 降到 52", 255)
    for i, t in enumerate([0, 3, 11, 15, 17, 24, 30]):
        x = 115+t*16
        f.add(text(x, 51, str(t), "td", "m"))
        f.add(line(x, 58, x, 208, "lnd"))
    for i, (name, start, peak) in enumerate([("重叠", 11, 68), ("错开", 15, 52)]):
        y = 63+i*80
        f.add(text(18, y+23, name, "tb"), i)
        f.add(text(18, y+44, f"峰值 {peak}", "td"), i)
        f.add(bar(115+3*16, y, 12*16, 20, "第一批 16", "cb"), i)
        f.add(bar(115+start*16, y+22, (24-start)*16, 20, "第二批 16", "ca"), i)
        f.add(bar(115+14*16, y+44, 48, 20, "+6", "cw"), i)
    finish(f, "两组都有 30 个常驻描述符。交接阶段另外需要六个，计划上限为 64。")


def mappings():
    f = panel("mapped-views", "同一个文件独立映射两次，只改第一份的切片", 221)
    labels(f, [204, 373, 546], ["第一份", "第二份", "从文件读回"])
    for i, name in enumerate(["私有映射", "共享映射"]):
        y = 72+57*i
        f.add(text(18, y+23, name, "tb"))
        for j in range(3):
            changed = i or j == 0
            f.add(box(126+j*170, y, 156, 36, "10  21  31  40" if changed else "10  20  30  40",
                      "cw" if changed else "cb"), i)
    finish(f, "原始切片为 20、30。另存的独立副本加 7 后得到 27、37，不参与上面两行的共享。")

    f = panel("mapped-rss", "每个进程的 RSS 都为四页，映射的物理页数却不同", 264)
    labels(f, [137, 349, 545], ["进程 0", "进程 1", "PSS 合计"])
    for i, (a, b, total) in enumerate([("ABCD", "ABCD", 4), ("AbCD", "ABCD", 5), ("AbCD", "ABcD", 6)]):
        y = 72+i*51
        for j, seq in enumerate([a, b]):
            for k, name in enumerate(seq):
                f.add(box(41+j*212+k*49, y, 43, 34, name, "cw" if name.islower() else "cb"), i)
        f.add(text(545, y+21, f"{total} 页", "tb", "m"), i)
    finish(f, "相同字母代表同一个物理页。小写为私有副本。这里只有两份映射，忽略其他使用者。")


def shards():
    f = panel("shard-overlap", "三次都写了十二字节，只有一份正确", 239)
    labels(f, [219, 346, 473, 583], ["偏移 0", "偏移 4", "偏移 8", "比对"])
    for i, (name, values) in enumerate([
        ("重复首段", ["AAAA", "全零", "CCCC"]),
        ("乱序完整", ["AAAA", "BBBB", "CCCC"]),
        ("混入旧段", ["AAAA", "XXXX", "CCCC"]),
    ]):
        y = 70+i*46
        f.add(text(18, y+22, name, "tb"), i)
        for j, s in enumerate(values):
            cls = "cw" if s in ("全零", "XXXX") else "cb"
            f.add(box(158+j*127, y, 121, 34, s, cls), i)
        f.add(text(583, y+22, "通过" if i == 1 else "失败", "tb", "m"), i)
    finish(f, "第一行只覆盖八个不同的位置。第三行虽然覆盖全部位置，内容仍然与目标版本不符。")

    f = panel("shard-unlink", "同一个文件名，先后关联两个不同对象", 245)
    labels(f, [70, 224, 382, 538], ["阶段", "打开的旧句柄", "当前路径", "新打开的结果"])
    for i, (name, link, value) in enumerate([
        ("初始", "原文件", "4 MiB"),
        ("移除路径", "不存在", "无法打开"),
        ("同名新建", "新文件", "3 字节"),
    ]):
        y = 69+i*48
        f.add(text(70, y+22, name, "tb", "m"))
        f.add(box(158, y, 132, 34, "4 MiB", "cb"), i)
        f.add(box(314, y, 132, 34, link, ["cb", "c0", "ca"][i]), i)
        f.add(arrow(450, y+17, 467, y+17, f.name), i)
        f.add(box(472, y, 132, 34, value, ["cb", "cw", "ca"][i]), i)
    finish(f, "在本机 Unix 文件系统上，移除路径不会让仍打开的旧句柄自动指向后来同名的新文件。")


def pids():
    f = panel("pid-chain", "计算新增任务的余量，取每一层中最紧的约束", 240)
    f.add(rect(20, 48, 598, 145, "c0", 6))
    f.add(text(32, 71, "上级    当前 305，本层无上限", "tb"))
    f.add(rect(36, 85, 560, 93, "cw", 6), 1)
    f.add(text(48, 108, "实例父组    当前 102 / 112，余量 10", "tb"), 1)
    f.add(box(50, 123, 288, 39, "服务子组   38 / 64，余量 26", "cb"), 2)
    f.add(box(348, 123, 234, 39, "其余任务   64", "c0"), 2)
    finish(f, "父组已经包含服务子组的 38 个任务。即使叶子还有 26 个空位，新增 14 个仍然会越界。")

    f = panel("pid-pools", "一次提交的工作数量与在场线程数量", 267)
    labels(f, [266, 490], ["第一轮", "第二轮"])
    for i, name in enumerate(["同一线程池", "两个独立池"]):
        y = 65+i*86
        f.add(text(18, y+36, name, "tb"))
        for j in range(4):
            for k in range(2):
                active = not i or (j//2 == k)
                if i and k == 0 and j >= 2:
                    continue
                label = ("执行" if active else "等待") if j % 2 == 0 else ""
                f.add(bar(164+k*223, y+j*18, 205, 16, label, "ca" if active else "c0"), i)
    finish(f, "下方第二轮由另一只池执行，左池两条线程仍然存活。灰色为闲置，空白表示尚未启动。")


if __name__ == "__main__":
    for build in (order, amp, join, workers, storage, aer, rdma, publish, denominator, unused, exchange, recompute, descriptors, mappings, shards, pids):
        build()
