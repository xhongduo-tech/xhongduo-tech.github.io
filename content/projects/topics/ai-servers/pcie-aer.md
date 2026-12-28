---
title: 同样慢了一半，先看 PCIe 降宽还是纠错计数
summary: 把链路协商值、端点分类与根端口消息放回同一条 PCIe 路径。用四份对照记录检验限速猜想，找出哪些错误可以相加，哪些证据仍然不足以宣布硬件故障。
points:
  - 定位链路两端与上游瓶颈
  - 正确解析 AER 消息与分类
  - 用同工作量对照诊断带宽减半
src: "[Linux 的 PCIe AER 驱动](https://docs.kernel.org/PCI/pcieaer-howto.html) · [AER 统计文件格式](https://www.kernel.org/doc/Documentation/ABI/testing/sysfs-bus-pci-devices-aer_stats) · [Linux 6.12 的链路状态读取](https://github.com/torvalds/linux/blob/v6.12/drivers/pci/pci-sysfs.c) · [NVIDIA SMI 的 PCI 字段](https://docs.nvidia.com/deploy/nvidia-smi/index.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/pcie-cxl, ai-servers/numa-transfer, ai-servers/monitoring, ai-servers/fabric-hotspots]
tags: [PCIe, AER, 错误计数, 服务器验收, 性能诊断]
---

## 哪一段只有八条通道

机器验收时，主机到加速卡的大块拷贝只有另一台的一半。买的是同一种卡，卡的规格表上写着 PCIe 5.0 ×16。值班记录里恰好出现三条可纠正错误。是链路少了一半通道，还是设备一直在重传？

先确定这组数据经过哪一段。主机内存、根端口、交换芯片、下游端口和加速卡可以构成一条路径。卡与下游端口之间协商到 ×16，只说明这一段成立。若交换芯片的上行只有 ×8，或者同一条上行还接着另一张繁忙的卡，从主机出发的数据可能在更早的位置就受限。两个设备之间的点对点传输则未必通过同一个上行。

{{fig:aer-path|端点和交换芯片的下行可为 ×16，上行仍可能是 ×8。根端口收到本层级的错误消息，端点统计从自己的视角看到的事件。}}

Linux 上先通过设备的完整域号、总线、设备号和功能号定位 `/sys/bus/pci/devices/` 里的链接，沿真实路径记录父端口与交换层级。每段分别查看 `current_link_speed`、`current_link_width` 及对应的 `max_link_speed`、`max_link_width`。同时记录加速卡的稳定标识和机器启动代次。下次重启后同一总线地址未必还对应同一块卡。

NVIDIA 的管理文档提醒，设备空闲时当前代际和宽度可能降低。应在负载进入稳定区后采样，与停机前后的读数并列保存。对采用其他主机互联的集成平台，先核实这条 PCIe 链路是不是主数据通道。拿辅助设备的协商值解释整机吞吐会偏离目标。

## 三种看起来都叫“错误数”的读数

PCIe 的高级错误报告机制简称 AER。可纠正错误由硬件处理，和不可纠正的非致命、致命错误在处置上有区别。这里只用可纠正记录示范统计。出现不可纠正错误、设备消失或恢复失败时，应按平台的故障处置流程隔离和复核，不能只用下面的带宽比例作放行判断。

| 文件或记录 | 数的是什么 | 一个反例 |
| --- | --- | --- |
| `aer_dev_correctable` 内的分类行 | 该设备观察和报告的各类可纠正错误 | 一条报告可能同时带多个分类 |
| 同文件内 `TOTAL_ERR_COR` | 该设备的可纠正消息总数 | 分类增量合计为五，消息可只有三条 |
| 根端口的 `aer_rootport_total_err_cor` | 报到根端口的本层级消息，含根端口自身 | 与端点计数直接相加会重复计算部分消息 |
| 内核日志 | 经过日志级别与输出控制后留下的记录 | 支持限速的内核可能压低可见日志行数 |

设备的计数表示它看到并报告的错误。链路另一端也可能是实际记录错误的一方。端点为零而根端口有增长时，应沿同一层级检查相邻端口和其他分支。反过来，根端口有三条也不能直接归到某一张卡。驱动未获得报告控制权、设备不支持或接口不可见，都可能导致统计文件不存在。缺少观测和观测值为零要分栏。

## 写一个不吞掉缺失值的读取器

下面用临时目录构造符合 Linux AER 文本格式的三行节选，测试读取和差分。示例数据为教学输入。`read_endpoint` 只读，`fixture` 只用于生成临时测试数据。接入 Linux 采集器时仅调用前者，保留原始文件和采集时间，不要向设备目录写入任何内容。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

def read_endpoint(device):
    try:
        rows = (device / "aer_dev_correctable").read_text().splitlines()
    except FileNotFoundError:
        return None
    counts = {}
    for line in rows:
        if not line.strip():
            continue
        label, value = line.rsplit(None, 1)
        if label.strip() in counts:
            raise ValueError("重复行")
        counts[label.strip()] = int(value)
    if "TOTAL_ERR_COR" not in counts:
        raise ValueError("缺少消息总数")
    return counts

def delta(before, after):
    if before is None or after is None:
        return "计数不可用"
    if before.keys() != after.keys() or any(after[k] < before[k] for k in before):
        return "分段后再比"
    return {k: after[k] - before[k] for k in before}

with TemporaryDirectory() as tmp:
    dev = Path(tmp)
    print(read_endpoint(dev))
    def fixture(rx, bad, messages):
        text = (f"Receiver Error {rx}\nBad TLP {bad}\n"
                f"TOTAL_ERR_COR {messages}\n")
        (dev / "aer_dev_correctable").write_text(text)
        return read_endpoint(dev)
    a = fixture(31, 9, 35)
    b = fixture(34, 11, 38)
    print(delta(a, b))
    print(delta(b, fixture(1, 0, 1)))
    print(delta(None, a))
```

```output
None
{'Receiver Error': 3, 'Bad TLP': 2, 'TOTAL_ERR_COR': 3}
分段后再比
计数不可用
```

用行尾最后一个空白分割字段，才能保住多词名称。两次采样中接收错误增加 3，坏事务层包增加 2，消息总数只增加 3。若将三行全部相加，会把同一份记录写成 8 次。第三份快照出现计数倒退，需要切开时间段。仅靠数值递增也不能排除中途重置后又超过旧值，因此还要比较启动代次、驱动重载与链路事件。

## 在同一个数量级上比较四份快照

沿用 [PCIe 与 CXL]({{base}}/project/ai-servers/pcie-cxl/) 中 Gen5 的 32 GT/s 与 128b/130b 编码。对每条通道按编码后的比特率除以 8，再乘通道数。得到单向 ×16 约 63.02 GB/s，×8 约 31.51 GB/s。协议头、流控与软件开销尚未扣除，故这是容量上界。下面假设每轮只搬一个方向，计时覆盖同一批拷贝的完整完成边界。

```python
# 负载组、宽度、每批 GiB、批数、总秒数、端点纠正消息增量
tests = [
    ("A", 16, 4, 100, 8.0, 3),
    ("B", 8, 4, 100, 15.9, 3),
    ("C", 16, 4, 10, 1.6, 3),
    ("D", 16, 4, 100, 16.0, 0),
]
for name, width, size, runs, seconds, messages in tests:
    ceiling = 32e9 * width * 128 / 130 / 8
    amount = size * runs * 2**30
    measured = amount / seconds
    assert 0 < measured <= ceiling
    print(name, f"{ceiling/1e9:.2f}", f"{measured/1e9:.2f}",
          f"{measured/ceiling:.1%}", f"{messages/(amount/2**40):.2f}")
```

```output
A 63.02 53.69 85.2% 7.68
B 31.51 27.01 85.7% 7.68
C 63.02 26.84 42.6% 76.80
D 63.02 26.84 42.6% 0.00
```

输出依次是编码后上界、有效载荷速率，两者单位均为十进制 GB/s，随后是占上界的比例，以及每传输 1 TiB 应用数据对应的端点纠正消息数。最后一列是按本次工作量归一化的诊断读数，包含同设备背景活动的影响，不能解释为链路误码率。以下四组都是合成算例，没有测量真实 PCIe 设备。

{{fig:aer-controls|每行浅色长度是当前宽度的编码后上限，实色为算例的应用吞吐。B、C、D 的吞吐看起来接近，先按各自路径换算，上限占比就分成两档。}}

A 和 B 各搬 400 GiB，都增三条消息。B 的吞吐降到 27.01 GB/s，但它占本段上界的比例和 A 很接近。先查为什么负载下只协商到 ×8，包括上游能力、插槽配置与共享情况。尚无必要把一半吞吐差额记成重传损失。

C 只搬 40 GiB，消息数也是三条。按工作量折算是 A 的十倍，但样本更小，可能恰逢一次成簇事件。D 的吞吐与 C 相同，宽度也是 ×16，却没有该类消息增长。可见带宽降低并不要求这项计数一定增长。需要进一步区分主机内存所在节点、传输方向、上游共享和应用的提交深度。

## 把下一次采样变成有判别力的对照

先固定设备、源内存位置、方向、每批字节、并发深度与同步边界。记录每个稳定窗口开始和结束的设备身份、各段当前速率与宽度、端点与根端口计数、同一层级其他流量。让相邻设备从空闲变为执行相同方向的复制，其余条件不变。若两张卡单独都快，同时变慢且总吞吐接近共同上行的能力，优先解释共享瓶颈。

若单卡独占也慢，把主机内存固定在不同 NUMA 节点，做[本地与远端内存对照]({{base}}/project/ai-servers/numa-transfer/)。若性能损失只在错误增长的窗口反复出现，保存相同工作量的干净窗口作为对照，交给设备与平台团队复核。不要把一轮测试的相关性写成故障结论。复测后的交付记录应能回答，现象跟着设备、路径、负载，还是只跟着一次偶然的时间窗口。
