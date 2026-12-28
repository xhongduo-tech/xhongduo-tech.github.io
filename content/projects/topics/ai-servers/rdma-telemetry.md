---
title: 同一只 RDMA 端口，为什么能算出四倍带宽差
summary: 对同一段端口计数做两次单位核算，沿 RoCE 暂停帧的方向找出哪一侧要求减速。再用三个完全不同的时间分布证明，只有累计暂停时长无法还原尾部拥塞。
points:
  - 换算端口传输计数与等待刻度
  - 区分收到和发出暂停的含义
  - 用独占负载和错峰对照复核争用
src: "[Linux 6.12 的 InfiniBand sysfs 接口](https://github.com/torvalds/linux/blob/v6.12/Documentation/ABI/stable/sysfs-class-infiniband) · [mlx5 物理端口与优先级计数](https://docs.kernel.org/networking/device_drivers/ethernet/mellanox/mlx5/counters.html) · [NVIDIA 的 RoCE 配置与拥塞机制](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-57/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/infiniband-roce, ai-servers/fabric-hotspots, ai-servers/pcie-aer, llm-inference/pd-transport]
tags: [RDMA, InfiniBand, RoCE, 端口计数, PFC]
---

## 监控说只有 10 GB/s，任务却传完了 10 GB

一个传输任务用了四分之一秒。服务日志显示提交了 10 GB，端口曲线却只到 10 GB/s。若这 10 GB 确实在同一方向、同一段时间内经过了这个端口，平均速率应该是 40 GB/s。先检查端口曲线究竟读了什么。

从 Linux 主机可见的 RDMA 接口中找到设备与端口，记录 `/sys/class/infiniband/设备/ports/端口/` 下的 `link_layer`、状态和速率。再看 `counters` 中的字段。以下方法针对 Linux 6.12 文档中明确规定单位的 `port_xmit_data` 与 `port_rcv_data`。它们给出相应方向的数据八位组数除以 4。对两次读数求差后，需要乘回 4 才是字节。

这项换算不适用于名字带 `bytes` 且文档已说明是字节的以太网字段。也不要因为某块卡用了四条物理通道再乘一次 4。端口计数的单位由接口定义，和你猜测的内部路径数量无关。

{{fig:rdma-units|同一对发送计数相差 25 亿个单位，每单位 4 字节。时间窗 250 毫秒，正确结果为 40 GB/s。直接将计数当作字节，结果低四倍。}}

## 先把采样器验明白

下面给出可直接替换输入的差分函数。时间来自同一主机的单调时钟，实际使用时还要确保前后是同一台机器、同一设备、同一端口和同一计数代次。程序中的数据为合成快照。发送、接收两项分别换算，最后一项保留原始单位。

```python
def read_window(a, b):
    # 代次、单调纳秒、port_xmit_data、port_rcv_data、port_xmit_wait
    if b[0] != a[0]:
        return "代次变化"
    ns = b[1] - a[1]
    if ns <= 0 or any(new < old for new, old in zip(b[2:], a[2:])):
        return "无效区间"
    send, recv = [4 * (b[i] - a[i]) / ns for i in (2, 3)]
    return f"发送 {send:.2f} GB/s，接收 {recv:.2f} GB/s，等待 {b[4]-a[4]} tick"

initial = ("boot1", 0, 100, 200, 90)
end = ("boot1", 250_000_000, 2_500_000_100, 500_000_200, 1090)
print(read_window(initial, end))
print(read_window(end, ("boot1", 500_000_000, 2, 3, 4)))
print(read_window(end, ("boot2", 500_000_000, *end[2:])))
```

```output
发送 40.00 GB/s，接收 8.00 GB/s，等待 1000 tick
无效区间
代次变化
```

程序用字节除以纳秒，数值恰好等于十进制 GB/s。发送 40 GB/s 对应 320 Gb/s。假设该方向标称 400 Gb/s，端口数据速率相当于标称的八成。接收另有 8 GB/s，不能相加后说发送占了 96%。两个方向的流量可能来自不同请求，数据计数也不等同于应用净有效载荷。

`port_xmit_wait` 的定义是端口有数据要发，却因信用量不足或仲裁等原因，在整个计数刻度内没有发出的刻度数。没有该平台对计数周期和工作模式的说明，保留 tick。不能把这里的 1000 直接写成 1000 微秒，更不能把它和以太网优先级暂停计时相加。

遇到读数倒退，先分开核对设备重置、驱动重载与计数清零。只有知道计数宽度、期间没有重置且能限制最多回绕一次时，才有依据按模数修复。程序选择拒绝无法解释的区间。若相邻读数来自不同启动代次，即使计数值没有倒退也拒绝计算。

## 换到 RoCE 路径，先把箭头画对

下一组是独立的以太网案例。RoCE 使用的实际网卡、设备端口和流量所在优先级必须能一一对上。在支持相应接口的系统上，可以借助 `gid_attrs/ndevs` 的映射检查所用网络设备，结合运行时选路与交换机映射复核优先级。不能看到 RDMA 设备名就默认一定是物理端口 1、优先级 3。

以下按 Linux 的 mlx5 驱动文档读取物理端口按优先级划分的计数。`p` 代表已确认启用优先级流控的那一类。使用其他驱动时应先找到自己的字段说明。

| 站在本机端口看 | 收到或发出了什么 | 下一步应该看哪里 |
| --- | --- | --- |
| `rx_prio[p]_pause` | 收到对端发来的暂停帧 | 本机该优先级的发送为何被下游要求放慢 |
| `tx_prio[p]_pause` | 本机向链路对端发出暂停帧 | 本机接收路径或其后续处理能否及时吸收流量 |
| `rx_prio[p]_pause_duration` | 收到暂停后，该优先级没有发流量的累计微秒 | 对齐该优先级实际有发送需求的时间 |
| `tx_prio[p]_pause_duration` | 本端发出暂停所对应的累计微秒 | 和相邻端口对应方向、优先级的记录核对 |

最常见的误判是看见 `rx` 就去查本机接收太慢。这里 `rx` 指收到的是控制帧。假设服务器向交换机发送数据，交换机反向要求服务器暂停，服务器增长的是收到暂停的计数。它说明该跳有反压，拥塞源还可能在几跳之外。暂停帧数、暂停时长和应用等待又分别是三个指标。

## 两个优先级各暂停了多久，整口就停了多久吗

同一个 250 毫秒窗口，优先级 3 的接收暂停时长增量为 120000 微秒，优先级 4 为 80000 微秒。第一类占窗口的 48%，第二类占 32%。若直接相加得到 80%，隐含它们没有同时暂停。换一个同样满足读数的时间分布，答案就变了。

{{fig:rdma-overlap|两种优先级的累计时长始终是 120 和 80 毫秒。改变第二段的起点，至少一个优先级暂停的时间从 120 毫秒变到 200 毫秒。}}

程序按一毫秒网格构造三种已知暂停区间。实际物理计数只有总量，无法从中逆推出这些区间。结果中的后两项分别是至少一类和两类同时暂停的毫秒数。

```python
def partition(windows, width=250):
    # 教学回放的时间单位为 ms，每格 1 ms
    paused = {p: {t for a, b in spans for t in range(a, b)}
              for p, spans in windows.items()}
    assert all(s <= set(range(width)) for s in paused.values())
    busy = set.union(*paused.values())
    overlap = set.intersection(*paused.values())
    return [len(s) for s in paused.values()], len(busy), len(overlap)

for second in [(20, 100), (80, 160), (120, 200)]:
    print(second, partition({3: [(0, 120)], 4: [second]}))

for period in (250, 1000):
    pause_us = 120_000
    print(period, f"{pause_us / (period * 1000):.1%}")
```

```output
(20, 100) ([120, 80], 120, 80)
(80, 160) ([120, 80], 160, 40)
(120, 200) ([120, 80], 200, 0)
250 48.0%
1000 12.0%
```

三组累计计数完全相同，两类都暂停的时间却可以是 80、40 或 0 毫秒。即使两类都暂停，端口仍可能为其他优先级服务。反过来，收到暂停时本来没有数据排队，也不能把所有暂停时间记成业务损失。若同一段 120 毫秒暂停被放进一秒窗口，曲线只剩 12%。要研究一次 200 毫秒的尾延迟，先核对监控窗口是否细到足以支持这个判断。

## 设计一次能排除解释的重放

固定一份请求清单，先单独跑缓存传输，再单独跑训练归约，记录方向、每轮工作量、所用设备和完成分位数。然后让两者在相同窗口重合，最后保持工作量不变，把开始时刻错开。保留每个阶段开始和结束时的原始端口快照，不要只抄监控面板的最大值。

若只有重合时缓存交接变慢，且它所在的优先级收到暂停，继续沿[交换路径与热点]({{base}}/project/ai-servers/fabric-hotspots/)检查上行是否共用。如果传输引擎开始提交的时间已经推迟，网卡仍空闲，应优先排查描述符准备、主机调度与设备到网卡的路径。若连独占测试也受限，检查 [PCIe 协商与纠错]({{base}}/project/ai-servers/pcie-aer/)。

硬件扩展目录 `hw_counters` 可能有控制读数刷新周期的 `lifespan`。采样比实际刷新快会产生连续零和一次集中跳变。先核实该目录具体实现，不能把这一规则套给所有计数器。最终验收应同时提交应用完成时间、端口差分、采样粒度和重叠负载四类记录。在没有这些对照时，仅凭一项暂停增量不宜修改网络的流控策略。
