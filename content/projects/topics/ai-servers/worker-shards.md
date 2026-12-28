---
title: 训练一轮读了四十六条，源数据为何只有二十三条
summary: 在 DataLoader 的两个工作进程里读取同一条流。先复现不漏一条却整轮重复，再找出丢掉尾批后消失的七项。最后打乱每个训练进程的加载器数量，检查分片规则是否还成立。
points:
  - 复现迭代式数据集的双重复制
  - 逐工作进程核算尾批
  - 验证异构节点上的分片与负载
src: "[PyTorch 2.8 的数据加载与分片](https://docs.pytorch.org/docs/2.8/data.html) · [IterableDataset 接口示例](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/dataset.py) · [迭代式取数器如何处理尾批](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/_utils/fetch.py)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [ai-servers/sampler-recovery, ai-servers/uneven-join, ai-servers/loader-storage, ai-servers/cpu-quota]
tags: [DataLoader, IterableDataset, 多进程, 数据分片, 丢尾]
---

## 文件只有一份，迭代器有几份

数据源按顺序产生编号 0 到 22，共 23 条。两名训练进程各自启动一个 `DataLoader`，每个加载器再启两个工作进程。为了避免训练进程读到同样的数据，工程师让第一个训练进程只读偶数，第二个只读奇数。检查两个进程记录的编号集合，交集确实为空。

一轮结束后，计费系统却记了 46 条。若排障时只看两个进程之间的交集，找不到任何问题。丢失的信息在于**集合不保留出现次数**。每个工作进程都拿到了自己那份 `IterableDataset` 副本。相同的迭代逻辑在同一个训练进程下运行了两遍。

这里有两类编号。`rank` 是数据并行组内的训练进程编号，`worker_id` 是某一个加载器内部的工作进程编号。不同加载器都有自己的零号工作进程。只按后一种编号划分，同样会让多个训练进程各自读完一遍全量数据。

{{fig:workers-ownership|两个 rank、每个两名加载者。先按训练进程划奇偶，再在各自的子序列上每隔一个分给另一名工作进程。不同颜色代表最终的四个归属。}}

## 在同一个数据源上跑三次

下面使用 PyTorch 2.8.0 与 Python 3.12.16。代码按顺序模拟 rank 0 与 1 的启动，避免同时要求四个加载进程。每次创建的两个 `DataLoader` 工作进程都真实运行，使用 `spawn`。实验只传整数列表，`collate_fn=list` 避免引入张量搬运。没有启动 DDP，也没有让多个进程实际竞读远程分区。

执行前请确认终端的 Python 已安装 PyTorch。程序将脚本写进新建临时目录，使子进程可以导入顶层定义的类。`num_workers=0` 时 `get_worker_info()` 为 `None`，示例里的迭代逻辑把主进程本身视作唯一加载者。若改为零，还要移除构造器的 `multiprocessing_context` 参数。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > workers.py <<'PY'
from collections import Counter
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

class Stream(IterableDataset):
    def __init__(self, rank, parts, mode):
        self.rank, self.parts, self.mode = rank, parts, mode

    def __iter__(self):
        info = get_worker_info()
        wid, count = (info.id, info.num_workers) if info else (0, 1)
        start, stride = self.rank, self.parts
        if self.mode == "both":
            start += self.parts * wid
            stride *= count
        yield from range(start, 23, stride)

if __name__ == "__main__":
    for mode, drop in [("rank", False), ("both", False), ("both", True)]:
        counts, batches = Counter(), []
        for rank in range(2):
            loader = DataLoader(Stream(rank, 2, mode), batch_size=4,
                                num_workers=2, drop_last=drop, collate_fn=list,
                                multiprocessing_context="spawn")
            sizes = []
            for batch in loader:
                counts.update(batch)
                sizes.append(len(batch))
            batches.append(sorted(sizes))
        missing = sorted(set(range(23)) - counts.keys())
        print(mode, drop, sum(counts.values()), len(counts), batches, missing)
        if mode == "rank":
            assert counts == Counter(list(range(23)) * 2)
        else:
            assert counts == Counter(range(16 if drop else 23))
PY
python workers.py
)
```

```output
rank False 46 23 [[4, 4, 4, 4, 4, 4], [3, 3, 4, 4, 4, 4]] []
both False 23 23 [[2, 2, 4, 4], [1, 2, 4, 4]] []
both True 16 16 [[4, 4], [4, 4]] [16, 17, 18, 19, 20, 21, 22]
```

输出依次给出模式、是否丢弃尾批、总出现数、不同编号数、每个 rank 看到的批量大小和漏读编号。为了比较不同运行，批量大小已经排序，不能从这里恢复交付先后。

第一轮只按 rank 拆。每个偶数出现两遍，每个奇数也出现两遍。第二轮先按 rank 选择，再用工作进程编号从子序列里分片。起点是 `rank + parts × worker_id`，步长是 `parts × num_workers`。所有编号恰好出现一次。

## 丢掉的七项藏在哪里

第三轮有 4 个迭代器，各自生成 6、6、6、5 条，批量为 4。对于多进程迭代式数据集，自动组批时最后那个不完整批次由各个工作进程独立处理。前三个迭代器各丢两条，最后一个丢一条。它们留下的 4 个完整批次总计 16 条。若能先集中成一条流再组批，本来能保留 20 条。

{{fig:workers-tail|半透明区是各个工作进程各自凑不满四项的尾部。集中组批只丢 3 项，分开组批丢 7 项。}}

把各迭代器的条数记为 $n_j$，固定批量记为 $b$。分开丢尾时保留量为 $b\sum_j\lfloor n_j/b\rfloor$，集中丢尾则是 $b\lfloor\sum_j n_j/b\rfloor$。两者可能相差多个完整批次。由样本总量估计的 `len(loader)` 即使可用，也不能证明训练循环实际执行了多少步。这个示例的流没有提供 `__len__`。

每次都按同一顺序迭代时，漏掉的七项会在每轮都消失。若输入是按日期或难度排序的，这就可能成为长期偏差。可以选择不丢尾、持久化并跨轮接续尾段，或在有明确全局顺序的阶段统一组批。无论选哪一项，都要说明下一轮从哪里继续，是否允许样本重复。

## 不同服务器用了不同数量的工作进程

再看更隐蔽的错误。为绕开一台节点的 CPU 限额，三个训练进程分别配置 1、3、2 个加载者。有一段常见写法把二级编号压成 `rank × 本地工作进程数 + worker_id`，再按「训练进程数乘本地工作进程数」定步长。工作进程数全相同时可以成立。现在三组步长分别变成 3、9、6，彼此没有统一的全局编号空间。

```python
from collections import Counter

def layout(workers, sharder, n=34, batch=4):
    seen, lengths = Counter(), []
    for r, w in enumerate(workers):
        per_rank = []
        for j in range(w):
            if sharder == "flat":
                start, stride = r * w + j, len(workers) * w
            else:
                start, stride = r + j * len(workers), len(workers) * w
            ids = range(start, n, stride)
            seen.update(ids)
            per_rank.append(len(ids))
        lengths.append(per_rank)
    full = [sum(n // batch for n in sizes) for sizes in lengths]
    print(sharder, lengths, "完整批次", full)
    print("漏项", sorted(set(range(n)) - seen.keys()),
          "重复", sorted(i for i, c in seen.items() if c > 1))
    return seen

workers = (1, 3, 2)
assert layout(workers, "flat") != Counter(range(34))
assert layout(workers, "nested") == Counter(range(34))
```

```output
flat [[12], [4, 4, 4], [5, 5]] 完整批次 [3, 3, 2]
漏项 [1, 2, 7, 8, 19, 20, 25, 26] 重复 [3, 4, 5, 12, 21, 22, 23, 30]
nested [[12], [4, 4, 3], [6, 5]] 完整批次 [3, 2, 2]
漏项 [] 重复 []
```

两种写法每个训练进程内部都生成了看似合理的批量。第一种重复八个编号也漏掉八个编号，恰好抵消，读出总数依然是 34。第二种让所有人先按训练进程总数做同一次划分，再在各自内部使用不同数量的加载者，覆盖完全正确。另一种可行方案是先收集各组人数，用前缀和分配互不重叠的全局编号，并使用全组人数总和作为公共步长。

别停在「覆盖正确」这一步。第二种若按四项组批、各自丢尾，三个训练进程实际会拿到 3、2、2 个完整批次。进入同步训练后，这又可能变成一次[不等长输入故障]({{base}}/project/ai-servers/uneven-join/)。同一次验收要同时交付出现次数表和各进程批次数。

## 把编号规则搬到真实数据流

上面的步进公式依赖一个共同且稳定的源顺序。如果每个进程在不同时间读取不断变化的查询结果，序号 100 指向的可能是不同记录。先固定快照、文件清单或消息分区与偏移，再切分。对可切分的文件，尽量在读文件前完成分配，避免所有进程都解压全量文件再抛掉绝大部分记录。不能随机访问的压缩流应先按可独立读取的物理边界分片。

对一轮小样本，记录源快照、逻辑出现编号、训练进程、工作进程、组批编号和最终应用的更新号。预取出来却没用上的记录应与真正消费分开。先验证同一轮内没有意外重复或漏读，再做一次重启和一次工作进程数变化。若本来就带有加权重采样，预期清单应保存每次抽中的出现编号，不能把同一原始样本的合法多次抽取判成故障。更多重启细节见[采样器恢复]({{base}}/project/ai-servers/sampler-recovery/)。
