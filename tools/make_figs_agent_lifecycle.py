#!/usr/bin/env python3
"""长任务执行与评测配图。运行本文件重新生成。"""

from pathlib import Path

from research_figs import Fig, arrow, bar, box, dot, legend, line, rect, text

OUT = Path(__file__).resolve().parents[1] / "content/projects/topics/inference-deployment/figs"


def panel(name, title, height):
    f = Fig(name, 640, height, title)
    f.add(text(18, 24, title, "tb"))
    return f


def finish(f, note):
    f.add(text(18, f.h - 14, note, "ts td"))
    f.save(OUT, anim=True)


def chain(f, y, cells, step, x=18, width=130, gap=27, height=48):
    for i, cell in enumerate(cells):
        if i:
            f.add(arrow(x-gap+4, y+height/2, x-5, y+height/2, f.name), step)
        f.add(box(x, y, width, height, *cell), step)
        x += width+gap


def outbox():
    f = panel("outbox-gap", "待发责任与真正扣减分属两次提交", 256)
    for i, name in enumerate(["任务库", "工具库"]):
        f.add(text(18, 92+97*i, name, "tb"))
        f.add(line(81, 88+97*i, 618, 88+97*i, "lnd"))
    f.add(box(89, 60, 166, 56, "写意图和待发事件", "cb", "同一事务"), 0)
    f.add(arrow(173, 120, 268, 153, f.name), 1)
    f.add(box(224, 157, 182, 56, "写回执并扣减", "ca", "同一事务"), 1)
    f.add(arrow(365, 153, 498, 120, f.name), 2)
    f.add(box(456, 60, 163, 56, "更新完成标记", "cb"), 3)
    f.add(line(428, 44, 428, 216, "vb2"), 2)
    f.add(text(420, 53, "若此处退出", "td", "e"), 2)
    finish(f, "工具库已经提交，任务库里同一条事件仍然待发。恢复时需要核验原回执。")

    f = panel("outbox-stock", "初始 10 件，批准一次预留 4 件", 248)
    for x, s in [(105, "退出位置"), (262, "退出后库存"), (407, "未核验回执"), (554, "核验回执")]:
        f.add(text(x, 55, s, "td", "m"))
    for i, (where, after, broken) in enumerate([
        ("本地事务中", 10, 6), ("待发送时", 10, 6), ("工具已提交", 6, 2),
    ]):
        y = 71 + i * 48
        f.add(text(105, y+21, where, "tb", "m"), i)
        for j, (n, cls) in enumerate([(after, "cb"), (broken, "cw" if broken == 2 else "ca"), (6, "ca")]):
            f.add(box(198+146*j, y, 128, 34, f"{n} 件", cls), i)
    finish(f, "两组均用同一业务身份重放两次。执行请求数相同，真实扣减次数可以不同。")


def lease():
    f = panel("lease-gap", "暂停的执行器还持有旧结果", 268)
    for x, lab in [(146, "领取"), (302, "到期接管"), (443, "新结果提交"), (558, "旧请求到达")]:
        f.add(text(x, 52, lab, "td", "m"))
        f.add(line(x, 60, x, 216, "lnd"))
    for i, name in enumerate(["执行器 A", "执行器 B", "当前代次"]):
        f.add(text(18, 92+56*i, name, "tb"))
    f.add(box(108, 69, 76, 34, "第 1 代", "cb"), 0)
    f.add(bar(188, 69, 307, 34, "暂停，未获知任务已被接管", "c0"), 0)
    f.add(bar(500, 69, 116, 34, "仍带第 1 代", "cw"), 3)
    f.add(bar(302, 125, 141, 34, "第 2 代完成", "ca"), 1)
    f.add(bar(146, 181, 156, 34, "1", "cb"), 0)
    f.add(bar(302, 181, 314, 34, "2", "ca"), 1)
    f.add(arrow(558, 107, 558, 177, f.name, "w", "vb2"), 3)
    f.add(text(546, 147, "拒绝", "tb", "e"), 3)
    finish(f, "写入动作要校验任务编号、领取代次与当前状态。名称相同也不能跳过核验。")

    f = panel("lease-orders", "旧代次先交结果，应该接纳哪一份", 245)
    for x, lab in [(90, "规则"), (244, "接管完成"), (398, "旧请求 1 到达"), (552, "新请求 2 到达")]:
        f.add(text(x, 56, lab, "td", "m"))
    for i, cells in enumerate([
        [("只看执行中", "c0"), ("第 2 代执行中", "cb"), ("接受旧结果", "cw"), ("已完成，拒绝", "cw")],
        [("再核对代次", "c0"), ("第 2 代执行中", "cb"), ("代次不同，拒绝", "ca"), ("接受新结果", "ca")],
    ]):
        chain(f, 77+67*i, cells, i, x=23, width=134, gap=20)
    finish(f, "两次都只产生一个完成记录。沿提交资格核对，才能分辨内容究竟来自哪次领取。")


def history():
    f = panel("time-planes", "活动 A 在不同查询日呈现的有效安排", 289)
    f.add(text(18, 56, "查询日", "td"))
    for x, label in [(191, "活动第 5 天"), (360, "活动第 16 天"), (530, "活动第 31 天")]:
        f.add(text(x, 56, label, "td", "m"))
    for i, (d, name, vals) in enumerate([
        (5, "第 1 版", ["一号厅", "一号厅", "不在时段"]),
        (8, "第 2 版", ["二号厅", "二号厅", "不在时段"]),
        (10, "第 3 版", ["二号厅", "不在时段", "不在时段"]),
        (14, "第 4 版", ["已撤销"] * 3),
    ]):
        y = 69 + 44*i
        f.add(text(18, y+21, f"{d:02d}   {name}", "tb"), i)
        for j, s in enumerate(vals):
            cls = {"一号厅": "cb", "二号厅": "ca", "不在时段": "c0", "已撤销": "cw"}[s]
            f.add(box(110+169*j, y, 162, 37, s, cls), i)
    finish(f, "先看查询日已经发布的最新版本，再解释这份版本对目标日期的含义。")

    f = panel("time-restore", "第 10 天查询第 16 天，提前筛选会恢复已失效的日程", 277)
    f.add(box(18, 59, 149, 148, "可见版本", "cb"), 0)
    for i, s in enumerate(["1 版   [1, 30)", "2 版   [1, 30)", "3 版   [1, 12)"]):
        f.add(text(92, [86, 106, 177][i], s, "td", "m"), 0)
    for i, cells in enumerate([
        [("最新是 3 版", "ca"), ("检查日期", "c0"), ("不在时段", "ca")],
        [("筛出 1、2 版", "cw"), ("取最新 2 版", "c0"), ("二号厅", "cw")],
    ]):
        y = 70+80*i
        f.add(arrow(171, y+23, 198, y+23, f.name), i+1)
        chain(f, y, cells, i+1, x=202, width=123, gap=25)
    f.add(text(202, 58, "先查版本", "tb"), 1)
    f.add(text(202, 139, "先筛日期", "tb"), 2)
    finish(f, "每次修订完整替换上次发布。若为增量变更，要按其有效区间恢复状态。")


def state():
    f = panel("state-order", "五个事件的必要依赖", 221)
    for i, name in enumerate(["核对可用性", "用户批准"]):
        y = 50 + 72*i
        f.add(box(18, y, 129, 44, name, "cb"), 0)
        f.add(arrow(151, y+22, 211, 108, f.name), 1)
    chain(f, 84, [("实际改期", "ca"), ("权威回读", "cb"), ("通知用户", "ca")], 1,
          x=216, width=118, gap=25)
    finish(f, "批准只绑定明确的预约与目标日期。两项前置条件相互独立，可以交换顺序。")

    f = panel("state-undo", "最后都在第七天，写入历史却不同", 238)
    for i, (label, states) in enumerate([
        ("完整变更记录", [("第 5 天", "cb"), ("第 7 天", "cw", "批准前"), ("第 5 天", "cw", "还原"), ("第 7 天", "ca", "批准后")]),
        ("只看首尾", [("第 5 天", "cb"), ("第 7 天", "ca")]),
    ]):
        y = 49 + 81*i
        f.add(text(18, y+31, label, "tb"), i)
        if not i:
            chain(f, y, states, 0, x=135, width=101, gap=27, height=55)
        else:
            f.add(box(135, y, 101, 55, *states[0]), 1)
            f.add(arrow(240, y+28, 514, y+28, f.name, "i", "lnd"), 1)
            f.add(text(377, y+18, "中间的两次写入不可见", "td", "m"), 1)
            f.add(box(519, y, 101, 55, *states[1]), 1)
    finish(f, "对同一预约，第一个写入就发生在批准之前。还原日期不能消除这条越界记录。")


def horizon():
    f = panel("horizon-bins", "METR 公开快照中 GPT-4o (Inspect) 的逐桶通过率", 297)
    n = [24, 102, 150, 72, 42, 10, 24, 36, 72, 84, 72, 72, 40, 48, 128, 52, 16]
    wins = [24, 102, 150, 72, 40, 9, 18, 16, 33, 38, 22, 14, 7, 0, 2, 2, 1]
    for pct in range(0, 101, 25):
        y = 216 - 1.55*pct
        f.add(line(65, y, 614, y, "lnd"))
        f.add(text(56, y+4, f"{pct}%", "ts td", "e"))
    for i, (m, ok) in enumerate(zip(n, wins, strict=True)):
        x = 70 + i*32
        h = 155*ok/m
        if h:
            f.add(rect(x, 216-h, 23, h, "cb" if i < 6 else "ca", 1), i//4)
        f.add(text(x+11.5, 237, str(i-6), "ts td", "m"))
    f.add(text(65, 261, "桶号 k    人类时长从 2ᵏ 分钟到 2ᵏ⁺¹ 分钟，右端不含", "td"))
    finish(f, "METR Time Horizon 1.1 公开记录，按每次尝试等权汇总。每桶尝试数从 10 到 150 不等。")

    f = panel("horizon-roots", "同一批记录，拟合交点随权重和样本范围移动", 254)
    f.add(legend(366, 23, [("cb", "80% 交点"), ("ca", "50% 交点")], 122))
    for n in range(9):
        x = 153+53*n
        f.add(text(x, 55, str(n), "td", "m"))
        f.add(line(x, 64, x, 207, "lnd"))
    f.add(text(18, 55, "人类分钟", "td"))
    for i, (name, lo, hi) in enumerate([
        ("逐次等权", 1.588, 7.284),
        ("每桶同权", 1.243, 6.742),
        ("仅一分钟以上", .781, 5.354),
    ]):
        y = 99 + i*51
        f.add(text(18, y+4, name, "tb"), i)
        x, z = 153+53*lo, 153+53*hi
        if i == 2:
            f.add(rect(153, y-8, 53, 16, "cw", 0), i)
        f.add(line(x, y, z, y), i)
        for at, t, c in [(x, lo, "cb"), (z, hi, "ca")]:
            f.add(dot(at, y, c, 6), i)
            f.add(text(at, y-13, f"{t:.3f}", "ts tb", "m"), i)
    finish(f, "按 METR 数据独立做分桶教学拟合。第三行橙色区间没有参与拟合，左侧交点为外推值。")


def censor():
    f = panel("censor-runs", "八份后台委托能确认到哪一小时", 320)
    for i in range(7):
        x = 102 + 67*i
        f.add(line(x, 59, x, 278, "lnd"))
        f.add(text(x, 49, str(i), "td", "m"))
    f.add(text(18, 49, "小时", "td"))
    for i, (hour, kind) in enumerate([(1, 1), (2, 2), (2, 1), (3, 0), (4, 1), (5, 2), (5, 0), (6, 1)]):
        y = 65 + 27*i
        x = 102 + 67*hour
        f.add(text(18, y+13, f"任务 {i+1}", "ts td"))
        f.add(bar(102, y, 67*hour, 18, "", "cb"), i//2)
        if kind == 0:
            f.add(bar(x, y, 504-x, 18, "未知", "c0"), i//2)
        f.add(dot(x, y+9, ["cp", "ca", "cw"][kind], 7), i//2)
        f.add(text(531, y+13, ["观察结束", "交付", "永久终止"][kind], "tb"), i//2)
    finish(f, "每份从接单时刻算起。若已经永久停止，即使六小时未到也不能再算作仍有成功机会。")

    f = panel("censor-mass", "每个时刻，三个状态的概率和都等于 1", 290)
    f.add(legend(117, 51, [("ca", "累计成功"), ("cw", "累计终止"), ("c0", "仍可完成")], 160))
    for i, (ok, stop) in enumerate([(0, 0), (4, 0), (8, 4), (8, 4), (13, 4), (13, 9), (23, 9)]):
        y = 66 + i*27
        f.add(text(18, y+14, f"{i} 小时", "td"))
        x = 104
        for cls, n in zip(["ca", "cw", "c0"], [ok, stop, 32-ok-stop], strict=True):
            if n:
                f.add(bar(x, y, 16*n, 20, f"{n}/32", cls), i)
                x += 16*n
    finish(f, "第 3 小时只有观察结束，没有交付或永久终止。所有比例统一写成分母为 32 的分数。")


def memory():
    f = panel("memory-revision", "老记录里有问题里的词，新要求却只写了改发", 270)
    for i, (name, summary, cls) in enumerate([
        ("1   周报", "收件人甲组", "cb"), ("2   周报", "截止星期五", "c0"),
        ("3   日报", "收件人乙组", "c0"), ("4   周报", "以后改发丙组", "ca"),
        ("5   周报", "正文先校对", "c0"),
    ]):
        y = 45+i*39
        f.add(text(18, y+19, name, "tb"))
        f.add(box(121, y, 173, 30, summary, cls), 0)
        if i in (0, 3):
            f.add(arrow(298, y+15, 406, 120, f.name), 1)
    f.add(box(414, 87, 198, 66, "当前周报收件人", "ca", "丙组"), 1)
    f.add(text(513, 182, "旧约定和修订一起解释", "td", "m"), 1)
    finish(f, "检索到周报或收件人相关条目，还要核对是否有后续更正、适用主题和有效期限。")

    f = panel("memory-gates", "哪些证据能独立支持当前结论", 255)
    f.add(box(18, 47, 184, 53, "第 1 条和第 4 条", "cb", "原约定与更正"), 0)
    f.add(box(18, 111, 184, 53, "第 6 条", "cb", "完整的现行清单"), 0)
    f.add(arrow(206, 73, 260, 105, f.name), 1)
    f.add(arrow(206, 137, 260, 105, f.name), 1)
    f.add(box(265, 76, 149, 58, "满足任意一组", "ca"), 1)
    f.add(arrow(418, 105, 469, 105, f.name), 2)
    f.add(box(475, 76, 144, 58, "核对答案", "ca", "是否为丙组"), 2)
    f.add(box(18, 181, 600, 33, "检索候选     →     实际装入     →     最终引用     每一层分别检查", "c0"), 3)
    finish(f, "先按当时的可见版本确定证据组合。完整清单尚未发布时，第二条路径不可用。")


def policy():
    f = panel("policy-skew", "旧系统把更多的复杂任务送到了长流程", 280)
    f.add(legend(403, 24, [("cb", "短流程"), ("cw", "长流程")], 106))
    for i, (name, n) in enumerate([("简单", 90), ("复杂", 20)]):
        y = 52+41*i
        f.add(text(18, y+19, name, "tb"))
        f.add(bar(103, y, n*5, 29, str(n), "cb"), i)
        f.add(bar(103+n*5, y, (100-n)*5, 29, str(100-n), "cw"), i)
    f.add(line(18, 141, 620, 141, "lnd"))
    f.add(text(18, 165, "固定难度各占一半，比较全量采用同一流程时的加权通过率", "td"))
    for i, (label, n) in enumerate([("全短", 55), ("全长", 75)]):
        y = 178+i*34
        f.add(text(18, y+17, label, "tb"), 2)
        f.add(bar(103, y, n*5, 24, f"{n}%", ["cb", "cw"][i]), 2)
    finish(f, "上排为每种难度的实际分配数，下排使用相同任务构成。两者来自同一张教学分配表。")

    f = panel("policy-support", "一百次独立决策中，完全看不到目标动作的概率", 254)
    for i, p in enumerate([.5, .1, .01, .0]):
        y = 50+i*42
        f.add(text(18, y+19, f"选择 {p:.0%}", "tb"), i)
        val = (1-p)**100
        if val > .01:
            f.add(bar(123, y, 363*val, 28, "", "cw" if p else "cr"), i)
        else:
            f.add(line(123, y, 123, y+28, "vb"), i)
        label = f"{val:.2g}" if val < .01 else f"{val:.1%}"
        f.add(text(542, y+19, label, "tb"), i)
    finish(f, "前两行概率太小，图上仅标起点。最后一行根本不允许目标动作，加权无法恢复结果。")


def peer():
    f = panel("peer-notify", "同一个异步生成器，在两处不同的位置收到断线", 263)
    for i, (spec, cells) in enumerate([
        ("2.3", [("完成首次发送", "cb"), ("再次拉取", "c0", "等待新一段"),
                 ("接收断线", "cp", "取消流式任务"), ("清理已运行", "ca")]),
        ("2.4", [("取到第一段", "cb"), ("暂停在产出处", "c0", "外部正在发送"),
                 ("发送失败", "cp", "向外抛出异常"), ("清理尚未运行", "cw")]),
    ]):
        y = 52 + i*88
        f.add(text(18, y+34, spec, "tb"), i)
        chain(f, y, cells, i, x=64, width=120, gap=25, height=59)
    finish(f, "在响应退出后立刻检查。对已经开始的生成器，外层再显式关闭，两组最终均已清理。")

    f = panel("peer-owner", "申请名额早于第一次拉取时，谁能覆盖这段时间", 253)
    for x, cap in [(129, "申请名额"), (265, "提前退出"), (406, "首次拉取"), (575, "流结束")]:
        f.add(text(x, 53, cap, "td", "m"))
        f.add(line(x, 61, x, 204, "lnd"))
    for i, name in enumerate(["内部处理", "外部处理"]):
        f.add(text(18, 106+i*69, name, "tb"))
    f.add(bar(129, 81, 277, 41, "迭代器尚未进入，无法清理", "cw"), 0)
    f.add(bar(406, 81, 169, 41, "保护区间", "cb"), 0)
    f.add(bar(129, 150, 446, 41, "申请方覆盖整个占用区间", "ca"), 1)
    finish(f, "在提前退出的位置关闭迭代器，内部没有任何代码执行。名额要交给能够观察申请的组件。")


def backlog():
    f = panel("backlog-dispatch", "分发第二轮时有一条队列已经满了", 275)
    for x, s in [(204, "慢流，容量 1"), (435, "快流，容量 4")]:
        f.add(text(x, 55, s, "td", "m"))
    for i, (label, amount, state) in enumerate([
        ("首轮送达", 1, "继续"), ("等待空位", 1, "停住"), ("慢流终止", 4, "完成"),
    ]):
        y = 70+56*i
        f.add(text(18, y+26, label, "tb"), i)
        f.add(box(174, y, 60, 42, "0", "cw" if i else "cb"), i)
        for j in range(4):
            f.add(box(309+64*j, y, 60, 42, str(j) if j < amount else "",
                      "ca" if j < amount else "c0"), i)
        f.add(text(617, y+26, state, "td", "e"), i)
    finish(f, "灰格为空位。下面两行从首轮结束的同一状态出发，分别等待慢流与单独终止慢流。")

    f = panel("backlog-credit", "已经出队的 70 字节仍然占用预算", 258)
    for value in (0, 70, 100):
        x = 142+4*value
        f.add(line(x, 60, x, 215, "lnd"))
        f.add(text(x, 53, f"{value} B", "td", "m"))
    for i, s in enumerate(["刚入队", "发送等待中", "若再放 40 B"]):
        f.add(text(18, 97+49*i, s, "tb"), i)
        f.add(bar(142, 74+49*i, 280, 37, "排队 70" if i == 0 else "在途 70",
                  "cb" if i == 0 else "cp"), i)
        if i < 2:
            f.add(bar(422, 74+49*i, 120, 37, "可用 30", "c0"), i)
    f.add(bar(422, 172, 120, 37, "30", "ca"), 2)
    f.add(bar(542, 172, 40, 37, "10", "cw"), 2)
    finish(f, "额度上限 100 字节。发送作用域结束前若再接收 40 字节，就会越过右侧预算线。")


def gzip_stream():
    f = panel("flush-visible", "解码端每轮累计读到了几条事件", 256)
    for j, s in enumerate(["送入「新」", "送入「内」", "送入「容」", "结束压缩"]):
        f.add(text(203+116*j, 57, s, "td", "m"))
    for i, (name, counts) in enumerate([("仅收尾", (0, 0, 0, 3)), ("逐条刷新", (1, 2, 3, 3))]):
        y = 76 + i*69
        f.add(text(18, y+28, name, "tb"), i)
        for j, n in enumerate(counts):
            x = 162+116*j
            for k in range(3):
                f.add(rect(x+28*k, y, 24, 25, "ca" if k < n else "c0"), j)
            f.add(text(x+41, y+46, str(n), "tb", "m"), j)
    finish(f, "每个亮起的方块代表一条可完整还原的事件。最终结果相同，增量交付的时刻相差三次输入。")

    f = panel("flush-groups", "更频繁地交出压缩数据，会改变两项读数", 288)
    for x, s in [(18, "刷新间隔"), (126, "积压峰值（条）"), (376, "输出总量（字节）")]:
        f.add(text(x, 56, s, "td"))
    for i, (size, lag, volume) in enumerate([("1 条", 0, 452), ("4 条", 3, 246),
                                          ("10 条", 9, 200), ("仅收尾", 40, 150)]):
        y = 72 + i*45
        f.add(text(18, y+20, size, "tb"), i)
        for x, n, unit, cls in [(126, lag, 4.6, "cw"), (376, volume, 0.42, "cb")]:
            if n:
                f.add(rect(x, y, n*unit, 30, cls), i)
            f.add(text(x+n*unit+8, y+20, str(n), "tb"), i)
    finish(f, "固定 40 条相似事件与同一压缩级别。积压量按事件计数，不能直接换成毫秒。")


def cancellation():
    f = panel("cancel-gap", "等待者退出后，工作线程仍在闸门前等待", 277)
    for x, s in [(150, "工作开始"), (315, "请求取消"), (502, "打开闸门"), (596, "收尾")]:
        f.add(line(x, 63, x, 228, "lnd"))
        f.add(text(x, 54, s, "td", "m"))
    for i, s in enumerate(["请求协程", "工作线程", "异步名额"]):
        f.add(text(18, 99+56*i, s, "tb"))
    f.add(bar(150, 75, 165, 38, "等待结果", "cb"), 0)
    f.add(bar(315, 75, 281, 38, "已退出", "c0"), 1)
    f.add(bar(150, 131, 352, 38, "已运行，尚未返回", "cp"), 0)
    f.add(bar(502, 131, 94, 38, "结束", "ca"), 2)
    f.add(bar(150, 187, 165, 38, "占用", "cb"), 0)
    f.add(bar(315, 187, 281, 38, "等待取消时就已归还", "cw"), 1)
    finish(f, "若名额限制的是实际执行，等待者退出的时刻仍然过早。把归还动作移到工作完成的通知中。")

    f = panel("cancel-owner", "提交成功是归还责任的交接点", 243)
    f.add(box(18, 88, 126, 61, "已获名额", "cb"), 0)
    for i, (status, path, cls) in enumerate([
        ("提交抛错", "调用方处理异常", "cw"), ("提交成功", "底层工作完成", "ca"),
    ]):
        y = 48+87*i
        f.add(arrow(149, 119, 173, y+27, f.name), i+1)
        chain(f, y, [(status, cls), (path, "c0"), ("归还一次", "ca")],
              i+1, x=179, width=128, gap=26, height=54)
    finish(f, "两个分支互斥。请求取消时仅放弃等待，成功提交的工作由底层完成回调收尾。")

def templates():
    f = panel("chat-bos", "解码后都显示「颜色」，输入编号却差了一位", 261)
    for i, (name, vals) in enumerate([
        ("直接分词", [1, 3, 5, 2, 4]), ("再次分词", [1, 1, 3, 5, 2, 4]),
    ]):
        y = 59 + i*82
        f.add(text(18, y+35, name, "tb"), i)
        for j, n in enumerate(vals):
            s = {1: "起始", 2: "消息结束", 3: "用户", 4: "助手", 5: "颜色"}[n]
            cls = "ca" if n == 5 else "cw" if i and j == 0 else "cb"
            f.add(box(100+87*j, y, 82, 60, str(n), cls, s), i)
    finish(f, "下行的通用后处理额外补了一枚起始标记。只比较去掉控制词元的文字，两条输入没有区别。")

    f = panel("chat-mass", "固定查询，把相同的起始键再放入一次", 251)
    for x, s in [(18, "情形"), (220, "未归一化权重"), (393, "加权和"), (490, "总权重"), (579, "结果")]:
        f.add(text(x, 55, s, "td", "m" if x != 18 else ""))
    for i, (label, vals, totals) in enumerate([
        ("参考", [2, 1, 3, 1, 1], ["2", "8", "1 / 4"]),
        ("重复", [2, 2, 1, 3, 1, 1], ["−2", "10", "−1 / 5"]),
    ]):
        y = 75 + i*68
        f.add(text(18, y+26, label, "tb"), i)
        x = 87
        for n in vals:
            f.add(bar(x, y, 26*n-2, 43, str(n), {1: "c0", 2: "cw", 3: "ca"}[n]), i)
            x += 26*n
        for j, x in enumerate([393, 490, 579]):
            f.add(box(x-37, y, 74, 43, totals[j], "cb" if j == 2 else "c0"), i)
    finish(f, "起始键的值为 −2，内容键为 2，其余为零。多一次权重为 2 的负贡献，分子就少了 4。")


def state_dict():
    f = panel("weight-half", "固定输入 [1, 2]，加载失败后出现第三种输出", 268)
    for x, s in [(18, "模型状态"), (215, "加权和"), (411, "偏置"), (566, "输出")]:
        f.add(text(x, 57, s, "td", "m" if x != 18 else ""))
    for i, (label, formula, bias, out, cls) in enumerate([
        ("原始", "1 × 1 + 1 × 2", "4", "7", "cb"),
        ("完整替换", "3 × 1 + 5 × 2", "7", "20", "ca"),
        ("部分写入", "3 × 1 + 5 × 2", "4", "17", "cw"),
    ]):
        y = 74 + i*52
        f.add(text(18, y+24, label, "tb"), i)
        f.add(box(129, y, 172, 39, formula, "ca" if i else "cb"), i)
        f.add(text(331, y+24, "+", "tb", "m"), i)
        f.add(box(366, y, 90, 39, bias, "ca" if i == 1 else "cb"), i)
        f.add(text(486, y+24, "=", "tb", "m"), i)
        f.add(box(516, y, 100, 39, out, cls), i)
    finish(f, "蓝色属于旧状态，绿色属于候选。即使抛出异常，已经复制的权重也可能留在模型对象里。")

    f = panel("weight-tie", "模型要求共享参数，来源却给了两个不同的值", 272)
    for i, (x, name) in enumerate([(18, "复制到当前参数"), (335, "分别替换参数")]):
        f.add(text(x+139, 55, name, "tb", "m"))
        for j, lab in enumerate(["输入层", "输出层"]):
            y = 76+77*j
            f.add(box(x, y, 91, 50, lab, "cb", f"来源为 {j+1}"), i)
            f.add(arrow(x+95, y+25, x+151, y+25 if i else 140, f.name), i)
            if i:
                f.add(box(x+156, y, 123, 50, f"参数 {j+1}", "cw", f"值为 {j+1}"), i)
        if not i:
            f.add(box(x+156, 110, 123, 60, "同一参数", "cw", "后写入的 2"), i)
    f.add(line(315, 45, 315, 220, "lnd"))
    finish(f, "两条路径的严格键检查都通过了。来源值的冲突与目标的共享约定仍要分别核查。")


def export():
    f = panel("export-window", "长度五恰好能暴露缺失的切片", 254)
    for j in range(5):
        f.add(text(167+72*j, 56, f"帧 {j+1}", "td", "m"))
    f.add(text(567, 56, "平均值", "td", "m"))
    for i, name in enumerate(["长度四", "长度五，参考", "长度五，错误"]):
        y = 70+47*i
        f.add(text(18, y+22, name, "tb"), i)
        for j in range(4 if i == 0 else 5):
            cls = ("c0" if i == 1 else "cw") if i and not j else "ca"
            f.add(box(133+72*j, y, 68, 36, str(j+1), cls), i)
        f.add(arrow(495, y+18, 518, y+18, f.name), i)
        f.add(box(524, y, 86, 36, ["2.5", "3.5", "3.0"][i], "cw" if i == 2 else "cb"), i)
    finish(f, "灰色表示应排除的旧帧。若它仍参与求平均，分子多 1，分母也从 4 变为 5。")

    f = panel("export-range", "同一个动态时间轴，哪些长度真的可用", 265)
    for j, n in enumerate([1, 3, 4, 5, 8, 128, 129]):
        f.add(text(206+63*j, 55, str(n), "td", "m"))
    for i, (label, tests) in enumerate([
        ("服务要求", [1, 1, 1, 1, 1, 1, 0]),
        ("导出程序接受", [0, 0, 1, 1, 1, 1, 0]),
        ("运行时返回结果", [1]*7),
    ]):
        y = 71+51*i
        f.add(text(18, y+25, label, "tb"), i)
        for j, ok in enumerate(tests):
            cls = "ca" if ok else "c0"
            if (i == 1 and j < 2) or (i == 2 and j == 6):
                cls = "cw"
            f.add(box(177+63*j, y, 58, 39, "是" if ok else "否", cls), i)
    finish(f, "仅列七个探针。1 和 3 没通过导出程序的检查，129 超出产品范围却能在运行时得到结果。")


def release():
    f = panel("release-layers", "同一次发布会在四个位置留下版本号", 243)
    chain(f, 60, [("发布方", "cb", "序号 3"), ("节点文件", "cb", "序号 3"),
                  ("进程对象", "cw", "仍为 1"), ("请求快照", "cw", "绑定 1")], 0, height=60)
    f.add(line(320, 46, 320, 140, "lnd"), 1)
    f.add(text(320, 158, "重新按路径读取并验证后，进程才能激活新版", "tb", "m"), 1)
    f.add(text(320, 187, "即使随后激活序号 3，已绑定的长请求仍然使用序号 1", "td", "m"), 2)
    finish(f, "图示普通配置卷的更新路径。环境变量与子路径挂载不能依赖相同的动态更新方式。")

    f = panel("release-order", "按提交时的序号决定是否激活", 280)
    for x, s in [(124, "2 开始"), (245, "3 就绪"), (366, "2 恢复"), (487, "4 就绪"), (587, "5 就绪")]:
        f.add(text(x, 54, s, "td", "m"))
        f.add(line(x, 62, x, 233, "lnd"))
    f.add(text(18, 104, "慢任务", "tb"))
    f.add(bar(124, 81, 242, 39, "序号 2 的验证暂停", "cb"), 0)
    f.add(bar(366, 81, 117, 39, "已过时", "cw"), 2)
    f.add(text(18, 158, "新任务", "tb"))
    for j, (x, s) in enumerate([(245, "通过"), (487, "不兼容"), (587, "回退")]):
        f.add(box(x-35, 135, 70, 39, s, "cw" if j == 1 else "ca"), [1, 3, 4][j])
    f.add(text(18, 215, "生效序号", "tb"))
    for step, x, width, lab in [(0, 124, 121, "1"), (1, 245, 342, "3"), (4, 587, 35, "5")]:
        f.add(bar(x, 191, width, 39, lab, "cp"), step)
    finish(f, "回退也使用新序号。无论验证任务何时返回，过时配置和不兼容组合都无法覆盖生效版本。")


if __name__ == "__main__":
    for build in (outbox, lease, history, state, horizon, censor, memory, policy, peer, backlog, gzip_stream, cancellation, templates, state_dict, export, release):
        build()
