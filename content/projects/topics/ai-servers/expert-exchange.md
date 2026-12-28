---
title: 专家都算对了，为什么词元收到了别人的结果
summary: 启动两个 Gloo 进程，把不同数量的词元送到各自专家再原路返回。沿发送矩阵、批内排列、回传和多专家合并检查每一行究竟属于谁。
points:
  - 按发送矩阵的列核对每端接收分段
  - 复现返回总量正确但原始行错位
  - 区分一对一路由和多专家累加
src: "[PyTorch 2.8 分布式集合通信](https://docs.pytorch.org/docs/2.8/distributed.html) · [PyTorch 稳定排序](https://docs.pytorch.org/docs/2.8/generated/torch.argsort.html) · [Megatron Core 的专家分发实现](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/collective-order, ai-servers/ddp-unused, llm-inference/moe-inference, llm-inference/parallel-comm]
tags: [专家并行, MoE, All-to-All, Gloo, 通信诊断]
---

## 总共七行，一行也没丢

混合专家模型的路由器给每个词元选好专家，设备按目的地把激活交换出去，算完后再交换回来。上线测试时所有设备都正常完成，发出的行数与回来的行数相等，结果也没有无穷值，只有一部分位置与单机参考不符。

先把专家换成很容易手算的运算。进程 0 的专家原样返回，进程 1 的专家把输入乘 2。每个词元只携带一个可识别的整数。若连这样的系统都无法还原参考值，先查交换和重排，暂时不需要分析低精度矩阵乘法。

## 分段信息从哪里来

约定所有发送者都按进程组内编号从小到大拼接。进程 0 有四个词元 10、11、12、13，目的地依次为 1、0、1、1。进程 1 有三个词元 20、21、22，目的地依次为 0、1、0。

| 发送端 | 送到 0 | 送到 1 | 本地总行数 |
| --- | ---: | ---: | ---: |
| 进程 0 | 1 | 3 | 4 |
| 进程 1 | 2 | 1 | 3 |

矩阵的一行给出一个进程的发送分段，一列给出一个进程的接收分段。进程 0 发送 [1, 3]，接收 [1, 2]。进程 1 发送 [2, 1]，接收 [3, 1]。包含本地发给自己的片段在内，共有七行参与计算，其中五行真正跨进程传递。

{{fig:exchange-count|左边横读发送量，右边横读接收量。每条有向边的发送行数必须和对端为这条边预留的接收行数相等。}}

只检查两个方向的合计还不够。下面故意换一张接收表，保持每个发送者的总量和每个接收者的总量都正确。逐对核验后仍能找出四处冲突。错误的表只在标准库程序里做检查，不会提交给真实通信后端。

```python
sent = [[1,3], [2,1]]
for received in [[[1,2],[3,1]], [[2,1],[2,2]]]:
    assert [sum(row) for row in received] == [sum(col) for col in zip(*sent)]
    assert [sum(row) for row in sent] == [sum(col) for col in zip(*received)]
    errors = []
    for i in range(2):
        for j in range(2):
            if sent[i][j] != received[j][i]:
                errors.append((i, j, sent[i][j], received[j][i]))
    print(errors)
```

```output
[]
[(0, 0, 1, 2), (0, 1, 3, 2), (1, 0, 2, 1), (1, 1, 1, 2)]
```

每个四元组依次给出来源、去向、来源计划发多少、对端计划收多少。上线排障先在小输入下收集这张表，逐边对齐，再给真实算子分配缓冲区。形状不符时，后端可能报错或等待，难以只靠发生异常的那个进程确定是哪一端算错了数量。

## 可运行的双进程往返

使用 Python 3.12.16、PyTorch 2.8.0 和本机 Gloo 后端。Bash 脚本把程序放入临时目录，按模块启动两个 CPU 进程。两边先各送给对方一个计数，由第一次 `all_to_all_single` 收到属于本端的接收分段。随后按目的地稳定排序，把同一目标的词元放在一起，第二次交换数据。

返回时每个专家保持收到的行顺序。原来从各来源收到多少，现在就分别发回多少，对应两组分段参数互换。PyTorch 2.8 将这个接口标为实验性，分段长度沿第 0 维计数。示例每行只有一个整数，换成隐藏向量时仍应按行提供长度，不能再乘隐藏维度。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > exchange.py <<'PY'
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

def route(rank, dst):
    ids = torch.arange(len(dst), dtype=torch.long) + (rank+1)*10
    order = torch.argsort(dst, stable=True)
    send = torch.bincount(dst, minlength=2)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    packed = ids[order].contiguous()
    arrived = torch.empty(int(recv.sum()), dtype=ids.dtype)
    dist.all_to_all_single(arrived, packed, recv.tolist(), send.tolist())
    result = arrived * (rank+1)
    back = torch.empty_like(packed)
    dist.all_to_all_single(back, result, send.tolist(), recv.tolist())
    restored = torch.empty_like(back)
    restored[order] = back
    assert torch.equal(restored, ids * (dst+1))
    return send.tolist(), arrived.tolist(), back.tolist(), restored.tolist()

def worker(rank, uri):
    dist.init_process_group("gloo", init_method=uri, world_size=2, rank=rank,
                            timeout=timedelta(seconds=30))
    for case in [([1,0,1,1], [0,1,0]), ([0,0], [0,1,0]), ([1,1,0,1], [1,0,1])]:
        pair = [None, None]
        dist.all_gather_object(pair, route(rank, torch.tensor(case[rank])))
        if rank == 0:
            for i, data in enumerate(pair):
                print(i, *data)
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python exchange.py
)
```

```output
0 [1, 3] [11, 20, 22] [11, 20, 24, 26] [20, 11, 24, 26]
1 [2, 1] [10, 12, 13, 21] [20, 22, 42] [20, 42, 22]
0 [2, 0] [10, 11, 20, 22] [10, 11] [10, 11]
1 [2, 1] [21] [20, 22, 42] [20, 42, 22]
0 [1, 3] [12, 21] [12, 20, 22, 26] [20, 22, 12, 26]
1 [1, 2] [10, 11, 13, 20, 22] [21, 40, 44] [40, 21, 44]
```

输出按进程编号排列。每行后四列为发送分段、专家实际收到的输入、原路回来的结果、恢复初始顺序后的结果。第一轮进程 0 的专家拿到 [11, 20, 22]，进程 1 的专家拿到 [10, 12, 13, 21]。若这一步已经不对，优先检查发送排序、分段和进程组内编号。

第二轮刻意让进程 0 向进程 1 发送零行。计数向量中仍然要为该目的地保留一个零，所有参与进程都要按一致顺序调用通信。这个测试只覆盖一条边为空的情形，不代表每个后端都能接受整个输入或输出为空的调用。

## 最后的排列为什么要反过来用

第一轮进程 0 的打包次序是 [1, 0, 2, 3]。交换回来得到 [11, 20, 24, 26]。第一个结果属于原始第 1 行，第二个结果属于第 0 行。需要把打包第 j 行放回 `order[j]` 指定的原位置。

{{fig:exchange-return|左边为进程 1 的初始顺序，中间按专家编号打包，右边是专家计算结果。最后一步沿原始行号放回，才能得到 20、42、22。}}

这里还有一个会让测试误通过的细节。第一轮的两次排序都刚好是一次交换，正向和逆向映射相同。若程序写成 `back[order]`，这两行数据看不出问题。第三轮把进程 0 的目的地改为 [1, 1, 0, 1]，稳定排序得到 [2, 0, 1, 3]，其中前三项形成长度为三的循环。此时同一份断言就能区分散写与再次正向取值。

## 一个词元发给两个专家

若每个词元要用两个专家，路由表的长度已经超过词元数。返回时两个结果要按各自门控权重累加。本例有两个原始输入 10 和 20。第一个词元给专家 1 的权重为 0.75，给专家 0 的权重为 0.25。第二个词元平均分配。下面将每次派发记成原始行、目标专家和权重，按专家排序后分别计算。

```python
jobs = [(0,1,.75), (0,0,.25), (1,0,.5), (1,1,.5)]
inputs = [10, 20]
packed = sorted(jobs, key=lambda row: row[1])
wrong = [0.] * len(inputs)
right = [0.] * len(inputs)
for source, expert, weight in packed:
    value = weight * inputs[source] * (1+expert)
    wrong[source] = value
    right[source] += value
print(packed)
print("覆盖", wrong, "累加", right)
assert right == [17.5, 30.]
```

```output
[(0, 0, 0.25), (1, 0, 0.5), (0, 1, 0.75), (1, 1, 0.5)]
覆盖 [15.0, 20.0] 累加 [17.5, 30.0]
```

直接覆盖会只留下最后一个分支，第一行变成 15，漏了专家 0 的 2.5。真实执行若在专家端还有一次按本地专家的重排，要先撤销那一层，再退回来源端。若设置了容量上限或丢弃部分分支，则需明确剩余门控权重是否重新归一化，不能自动沿用这里的目标值。

## 从正确性走向链路排查

先通过每条边的计数断言，再用可识别行号对照真实到达顺序，最后恢复真实激活、门控与专家。至少覆盖不等长、空边、三循环、同一个词元多个去向。若测试训练路径，还需要独立比较反向回传的梯度。上面的整数往返只验前向数据分发。

测链路时去掉对角线上留在本地的行数，用跨设备行数、每行元素数和元素字节数计算单程有效载荷。回程、路由元数据、容量填充另行记录。两个进程的本机实验没有经过跨节点交换网络，不能把运行时间换算成集群带宽。真正的热点还取决于设备放置、并发交换和跨机拓扑。
