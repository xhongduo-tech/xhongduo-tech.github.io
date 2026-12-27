---
title: 存档时四个分片，恢复只剩三台机器，该让谁读哪几行
summary: 从全局行号出发推导分片交集和读写偏移，复现总字节数正确但中间少一行的坏存档，再用本机 PyTorch DCP 实测从四个进程改成三个，查出漏装的状态。
points:
  - 源布局与目标布局
  - 缺口、重叠和相对偏移
  - 实测 DCP 改变进程数与漏装状态
src: "[PyTorch 分布式检查点教程](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) · [DCP 2.8 接口](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html) · [DTensor 布局](https://docs.pytorch.org/docs/2.8/distributed.tensor.html) · [进程组与会合文件](https://docs.pytorch.org/docs/2.8/distributed.html#shared-file-system-initialization)"
verified: 2026-12-27
updated: 2026-12-27
math: false
ran: Python 3.12.16
see_also: [ai-servers/elastic-restart, ai-servers/checkpoint-loading, ai-servers/sampler-recovery, ai-servers/async-checkpoint]
tags: [分布式存档, 重分片, DTensor, 读取放大]
---

## 旧的第四份文件还有人读吗

一张词嵌入表在训练时由四个工作者分行保存。故障后集群暂时只能调度三个工作者。若让每个新进程读回与自己 rank 同名的文件，旧的第四份文件就无人接管。即使第四份恰好很小，最后几行仍然是不可缺少的词元。

先把这件事和复制状态分开。数据并行的多个进程可能持有同一张完整表，重复保存的版本若完全一致，恢复时可以选择可用副本。本文讨论的是互不重复、合在一起才能构成一张表的逻辑分片。不能因为它们的文件名都包含进程编号，就沿用同样的读法。

PyTorch 分布式检查点可以在加载阶段根据目标布局重新分片。官方教程强调加载会利用调用方预先分配的存储。恢复时先建立正确的模型、设备布局和待加载状态，框架才能知道要把哪些数据放到哪些位置。下面用整数列表独立验证这项工作里的几何关系，不解析真实存档格式，也不把每个物理文件等同于一个分片。

## 把所有人放到同一根数轴上

设整张表有十二行，每行固定宽度。原布局依次保存半开区间 [0,3)、[3,6)、[6,9)、[9,12)。恢复时想让三名工作者各持四行，目标分别是 [0,4)、[4,8)、[8,12)。半开区间的右端不包含在内，所以相邻分片可以在同一个数字处交界。

第一个新进程需要旧片 0 的三行和旧片 1 的第一行。第二个新进程先从旧片 1 的第二行开始拿两行，再从旧片 2 的开头拿两行。第三个新进程需要旧片 2 的最后一行和旧片 3 的全部。没有任何一名新进程需要先在本地拼出整张表。

{{fig:reshard-grid|十二行按同一尺度排列，原来的三行一片变为四行一片。竖向比较同一列，就能找到目标行从哪一片读取。}}

对某一对源区间和目标区间，交集左端取两个起点的较大值，右端取两个终点的较小值。若右端不大于左端，直接跳过。否则读取行数为右端减左端。最容易混淆的是两个偏移，源端需要减掉源起点，目的端需要减掉目标起点。

例如旧片 [3,6) 和新片 [4,8) 相交于 [4,6)。源端从本地偏移 1 读，目标端却从本地偏移 0 写。把全局起点 4 同时当成两个本地下标，或将偏移 1 在两端通用，都会造成错位。

## 总行数对了，内容仍可能缺失

把原来的第二片从 [3,6) 平移到 [4,7)。四片长度仍然加起来等于十二行，第一片开头和最后一片末尾都没变。但第 3 行没有任何来源，第 6 行却有两个来源。若恢复程序按顺序写入一个预先清零的数组，覆盖和空洞都可能被悄悄吞掉。

下面要求每个逻辑位置恰好有一个来源。为了便于检查，用全局行号扮演数据本身。真实模型的各行不会自带编号，需要将相同的检查放在装载计划和元数据上，再用已知小张量做内容对照。

```python
def restore(src, dst, rows=12):
    cursor = 0
    for lo, hi in dst:
        if lo != cursor or not lo < hi <= rows:
            raise ValueError(("destination", cursor, lo, hi))
        cursor = hi
    if cursor != rows:
        raise ValueError(("short", cursor, rows))
    if any(not 0 <= a < b <= rows for a, b in src):
        raise ValueError("source bounds")
    result, reads = [], []
    for start, stop in dst:
        part = [None] * (stop - start)
        for i, (left, right) in enumerate(src):
            lo, hi = max(start, left), min(stop, right)
            if lo >= hi:
                continue
            reads.append((i, lo-left, lo-start, hi-lo))
            block = list(range(left, right))
            for j in range(hi-lo):
                offset = lo-start+j
                if part[offset] is not None:
                    raise ValueError(("overlap", start+offset))
                part[offset] = block[lo-left+j]
        if None in part:
            raise ValueError(("gap", start+part.index(None)))
        result.extend(part)
    return result, reads

src = [(0, 3), (3, 6), (6, 9), (9, 12)]
dst = [(0, 4), (4, 8), (8, 12)]
data, reads = restore(src, dst)
assert data == list(range(12))
print("第二名工作者", reads[2:4])
print("范围读", sum(r[3] for r in reads))
print("整片读", sum(src[i][1]-src[i][0] for i, *_ in reads))
for middle in [(4, 7), (2, 5)]:
    try:
        restore([src[0], middle, *src[2:]], dst)
    except ValueError as err:
        print(err)
try:
    restore(src, [(0, 4), (3, 7), (8, 12)])
except ValueError as err:
    print(err)
```
```output
第二名工作者 [(1, 1, 0, 2), (2, 0, 2, 2)]
范围读 12
整片读 18
('gap', 3)
('overlap', 2)
('destination', 4, 3, 7)
```

前两次故意修改源片，都维持了总行数。程序在发现第一个缺口或重叠时就停止，因此没有列出同一次修改制造的所有问题。做离线存档审计时，可以按起止点排序后扫描覆盖次数，收集所有空洞与冲突区间，便于定位需要重写的分片。若布局允许冗余，先区分合法复制和相互冲突的重复定义。

第三次只改目的布局。三名接收者仍各分到四行，第二名却从第 3 行开始，和第一名重复一行，漏掉第 7 行。即使每个人都能把自己的数组填满，全局仍会缺数据。这里要求接收区间按行号升序给出、彼此不重叠且恰好覆盖十二行。若进程编号与范围顺序不同，先连同所有者一起排序后再校验。

## 只需要十二行，存储却可能读了十八行

上例产生六段有效交集，每个新进程恰好需要从两份旧片里取数据。假设每个旧片是一个只能整体取回的对象，不同新进程之间也没有共享缓存。六段请求各取三行，共读十八行，真正使用十二行。若每行占 8 KiB，就从理想的 96 KiB 增长到 144 KiB。

{{fig:reshard-io|按交集读取时每名工作者取四行。按源对象完整读取时各取六行，旧片 1 与旧片 2 被不同工作者重复读取。}}

这不是对 DCP 读取策略的实测结论。若后端支持区间请求且没有额外对齐约束，就可能接近十二行。若对象先压缩再整体解码，逻辑上只请求其中一段也可能需要解压更多内容。按源片做一次读取再分发，可以降低存储重复读，却会引入额外的进程间通信和等待。

决定策略时同时记录有效字节、存储实际返回字节、读取请求数和最慢工作者耗时。若一次请求的固定开销远大于传输几行的时间，合并若干相邻小段可能比追求最小读取字节更快。还要检查并发取回多个整片时的主机峰值，恢复阶段的额外内存可能超过训练稳定运行时的占用。

## 四个进程写、三个进程读，少要一项会怎样

将前面的十二行交给真实的 PyTorch DCP。每个逻辑位置有两份数值，`row` 是行号，`slot` 是行号加一百，用来模拟与参数同形的历史量。写出时每个进程只构造自己负责的三项。读回时每个进程预先分配四项，填入不可能出现的负一，再逐项检查实际加载的值。

第一次读回故意只请求 `row`。如果框架能加载所请求的每一行，能否因此断言训练状态已经完整？第二次读回再把 `slot` 加入请求。每次读回都新建三个进程，不沿用上次的张量。

以下整段在 macOS、Python 3.12.16、PyTorch 2.8.0 和 Gloo 上用 CPU 跑过。需要能创建本地子进程和临时目录。三组进程共用同一存档，各用一个从未使用过的会合文件，以免旧的会合记录干扰下一组。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
echo "实验目录 $work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > rows.py <<'PY'
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor, Shard, init_device_mesh

from pathlib import Path
from datetime import timedelta
from torch.multiprocessing import spawn

def run(rank, size, rendezvous, mode):
    dist.init_process_group("gloo", rank=rank, world_size=size,
                            timeout=timedelta(seconds=60),
                            init_method=rendezvous)
    assert 12 % size == 0
    mesh = init_device_mesh("cpu", (size,))
    width = 12 // size
    ids = torch.arange(rank * width, (rank + 1) * width)

    def shard(local):
        return DTensor.from_local(local, mesh, [Shard(0)], run_check=True)

    if mode == "write":
        state = {"row": shard(ids), "slot": shard(100 + ids)}
        dcp.save(state, checkpoint_id="saved")
    else:
        keys = ["row"] if mode == "partial" else ["row", "slot"]
        state = {k: shard(torch.full_like(ids, -1)) for k in keys}
        dcp.load(state, checkpoint_id="saved")
        assert torch.equal(state["row"].to_local(), ids)
        if "slot" in state:
            assert torch.equal(state["slot"].to_local(), 100 + ids)
        dist.barrier()
        if rank == 0:
            print(size, "个进程全部校验通过，已加载", sorted(state))
    dist.destroy_process_group()

if __name__ == "__main__":
    for size, mode in [(4, "write"), (3, "partial"), (3, "full")]:
        uri = Path(mode).resolve().as_uri()
        spawn(run, args=(size, uri, mode), nprocs=size)
PY
python rows.py
)
```

```output
3 个进程全部校验通过，已加载 ['row']
3 个进程全部校验通过，已加载 ['row', 'slot']
```

这里只摘录程序的两行结果，临时目录和库警告因环境而异。第一轮同样成功退出，因为所有接收者都只要求读回 `row`。**加载成功只证明满足了这次请求。** 在加载之前，先从独立的训练状态清单构造必需键集合，对照每名工作者即将请求的键。不能靠遍历刚加载的字典来发现自己漏写的请求。各进程给 DCP 的键还要一致，不能让其中一名独自少请求一个键来测试遗漏。

这次实测只校验了两个一维整数张量的读回。十二能被四和三整除，所以 `from_local` 可以从等长分片推断全局形状。换成十行后，源与目标都可能出现短片，必须核对全局形状、步幅和实际切分规则。多版本恢复也应重新运行这项对照，DCP 没有承诺存档跨 PyTorch 版本兼容。这里未测网络、存储设备读放大或真实优化器的更新。

## 真正扩缩容时再检查三件事

先核对参数名、全局形状、元素类型和分片维度。按行切分的连续范围不能直接用于列分片。若从一维分行改成二维网格，需要分别求行列交集，并根据真实步幅搬运子矩阵。框架如何重建分布式对象，取决于保存元数据、目标状态和所用版本支持的布局。

再检查与参数关联的优化器状态。动量等同形张量可能需要跟随参数一起重排，更新计数等标量却可能属于复制状态。可沿[全书第 7.3.3 节]({{base}}/book/7-3/s3/)用小规模对照验证恢复后的下一次更新。只比较加载成功或模型前向结果，无法发现遗漏的历史量。

最后固定全局批大小和下一批逻辑样本，核对每名新工作者拿到的部分。四个工作者变为三个后，每个进程若仍沿用原来的局部批大小，优化器看到的总样本量已经改变。分片恢复回答了参数从哪里来，训练能否沿原路径继续，还要把样本、随机状态与数值归约方式一起纳入验收。

留一道独立练习。保持十二行和四个源分片不变，让两名工作者各读六行。这一次目标边界与源边界重合，每名工作者各读两份完整旧片。用脚本确认两种读取方式的总行数重新一致，再说明为什么少了一个接收端仍不保证恢复更快。
