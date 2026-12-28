---
title: 词表切到两张卡，第一名为什么可以直接合并，概率却不行
summary: 用两个真实 Gloo 进程模拟词表并行，分别合并原分数、局部概率和全局概率。再构造一个分片内截断后永远找不回重要候选的反例。
points:
  - 从本地前几名恢复全局排名
  - 用两轮标量归约校正全词表分母
  - 证明局部累计概率截断会改变候选集
src: "[PyTorch 2.8 分布式归约](https://docs.pytorch.org/docs/2.8/distributed.html) · [PyTorch topk 及并列值约定](https://docs.pytorch.org/docs/2.8/generated/torch.topk.html) · [稳定的 logsumexp](https://docs.pytorch.org/docs/2.8/generated/torch.logsumexp.html) · [Transformers 的 TopPLogitsWarper](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/generation/logits_process.py)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/sampling, llm-inference/sequence-scoring, llm-inference/parallel-comm, ai-servers/collective-order]
tags: [张量并行, 分片词表, 概率归一化, Top-k, Top-p]
---

## 先问两张卡在比较什么

同一个解码位置有七个合法候选。设备 0 保存编号 0 到 3 的原始分数 [8, 7, 6, 5]，设备 1 保存编号 4 到 6 的分数 [1, 0, −2]。为了对齐存储，第二张卡末尾还有一个填充列，测试时故意把它写成 100。

若直接从未过滤的列里选第一名，填充列会以绝对优势胜出。即使最终接口丢掉越界编号，若前面曾经让它参与归一化，其他七个合法词元的概率仍然会一并被压低。第一步是确定有效词表范围，在比较分数和计算分母之前排除填充位。

现在对两个合法分片各自归一化，取每个分片里得分最高的候选再比较。第一张卡上的 8 比第二张卡上的 1 大很多，归一化后却未必如此。因为在第二张卡上，1 需要竞争的只有 0 与 −2，其余四个强得多的候选从未出现在同一张表里。

{{fig:vocab-local|两个分片各自按局部归一化时，都独占一整份概率质量。原始分数只有 1 的候选，会被误抬到原始分数为 8 的候选之前。}}

## 为什么全局前 k 名可以从局部前 k 名恢复

固定所有候选都按同一套分数排序。若某个合法词元在自己的分片内已经排到第 k 名之后，它前面至少有 k 个更优候选。加入其他分片只会增加竞争者，它不可能突然进入全局前 k 名。因此每个分片保留至多 k 个候选，再把这些候选合并排序，足以找出全局前 k 名。

证明里有一个容易忽略的条件，所有分片必须遵循相同的并列值处理规则。假设两项分数完全相等，要求优先保留全局编号更小的一项，局部选取时也要执行这个规则。PyTorch 的 `topk` 文档没有保证并列元素的编号稳定。若业务要求所有与第 k 名同分的候选都保留，局部只传固定 k 项也可能不够。

本例采用不存在并列的原始分数，目标是找前三名。它们全在设备 0，分别是 0、1、2 号。若每张卡只传本地第一名，另外两个合法候选会直接消失。只有要取全局第一名时，每片第一名才足够。

## 分数需要同一个分母

希望返回对应的全词表对数概率时，设所有合法分数中的最大值为 M。每个分片先把自己的最大值送入最大值归约，拿到全局的 M。再在本地计算每个分数减 M 后的指数之和，送入求和归约，得到 Z。合法候选的对数概率可以写成

$$
M=\max_i s_i,\qquad
Z=\sum_j\exp(s_j-M),\qquad
\log p_i=s_i-M-\log Z.
$$

同一输出位置的所有候选都减去了相同的两个数，排序保持不变。即使某个词元不会成为最终前三名，它的指数质量仍然属于全词表分母。若先把词表裁成六个局部候选，再只对这六个计算归一化，得到的就变成另一个分布。

{{fig:vocab-normal|两轮标量归约分别得到最大值 8 和平移后的指数和。两端都持有同一对常数，局部词元分数才可以换算成能直接比较的全局对数概率。}}

## 两进程实际运行

以下使用 Python 3.12.16、PyTorch 2.8.0 和本机 Gloo 的两个 CPU 进程。Bash 脚本建立临时目录，启动独立模块。每个进程只对自己持有的分片执行归约前计算，再收集候选。为了提供一个可检查的裁判，测试夹具额外保存了完整的七个合法分数，专门用于最后一次单进程对照。

程序将每个候选表示为全局编号、原始分数、局部对数概率和全局对数概率。输出的 1、2、3 分别表示按后三项中的哪一项排序。所有传回候选的全局对数概率还会与完整参考逐个比较。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > vocab.py <<'PY'
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

def worker(rank, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    shards = [[8.,7.,6.,5.], [1.,0.,-2.,100.]]
    x = torch.tensor(shards[rank], dtype=torch.float64)
    ids = torch.arange(4) + rank*4
    x[ids >= 7] = -torch.inf
    peak = x.max()
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    denom = (x-peak).exp().sum()
    dist.all_reduce(denom)
    global_logp = (x-peak)-denom.log()
    local_logp = x.log_softmax(dim=0)
    values, order = x.topk(3)
    candidates = [(int(ids[i]), float(x[i]), float(local_logp[i]), float(global_logp[i]))
                  for i in order]
    gathered = [None, None]
    dist.all_gather_object(gathered, candidates)
    if rank == 0:
        pool = sum(gathered, [])
        for col in (1, 2, 3):
            print(col, [c[0] for c in sorted(pool, key=lambda c: -c[col])[:3]])
        ref = torch.tensor(shards, dtype=x.dtype).flatten()[:7].log_softmax(dim=0)
        for i, _, _, score in pool:
            assert abs(score - ref[i].item()) < 1e-12
        print("全局最大值、平移后分母", peak.item(), round(denom.item(), 6))
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python vocab.py
)
```

```output
1 [0, 1, 2]
2 [4, 0, 5]
3 [0, 1, 2]
全局最大值、平移后分母 8.0 1.554295
```

第一行与第三行都恢复了 0、1、2。第二行把第 4 号放到首位，第三名也换成了第 5 号。可见只对各自分片调用同一个 `log_softmax` 并没有建立共同口径。两次归约所得最大值为 8，平移后的指数和约为 1.554295。这个分母包括所有七个合法候选。

示例为便于打印使用对象收集接口，真实推理路径通常应以固定形状张量或引擎的专用通信算子传递分数和编号。这里只测试数值正确性，不测跨机通信代价。若某个分片没有合法候选，它对求和应贡献零。若整个词表都被屏蔽，则不存在可用的概率分布，需要在做无穷值相减之前明确处理。

## 把前 k 名换成累计概率，还能沿用证明吗

现在不用分数，直接给出已经在同一尺度上的概率质量。第一片有 39、22、14 个单位，第二片有 12、8、5 个单位，全表正好一百。按从大到小取最短前缀，让累计质量至少占 80%。

全局上，前三项合计 75，还要加上 12 才到 87。第一片内部却只需要达到 75 × 0.8 = 60，取 39 和 22 已有 61，局部规则会提前删掉 14。下面用精确的有理数阈值避免浮点临界值干扰。

```python
def retain(rows, fraction):
    ranked = sorted(rows, key=lambda row: (-row[1], row[0]))
    threshold = sum(n for _,n in rows) * fraction
    out = []
    mass = 0
    for i,n in ranked:
        out.append((i,n))
        mass += n
        if mass >= threshold:
            return out

from fractions import Fraction
p = Fraction(4,5)
a = [(0,39),(1,22),(2,14)]
b = [(3,12),(4,8),(5,5)]
print("全局", retain(a+b,p))
joined = retain(a,p) + retain(b,p)
print("各取后合并", joined)
print("对合并结果重新截断", retain(joined,p))
```

```output
全局 [(0, 39), (1, 22), (2, 14), (3, 12)]
各取后合并 [(0, 39), (1, 22), (3, 12), (4, 8)]
对合并结果重新截断 [(0, 39), (1, 22), (3, 12)]
```

两边各取八成再合并，虽然留下的总量为 81，却包含 8 而漏掉更大的 14。即使再对幸存者做一次截断，也无法从已经删除的条目中恢复 14。问题在于每片独立满足累计比例，并不能保证留下全局按分数排列的连续前缀。

## 从小算例走到发布验收

先保存同一行完整参考，核对本地词表到全局编号的映射。把最高分移到最后一个合法列，再把全部高分集中在一张卡上，另外准备一份分片大小不同的输入。分别比较全局前 k 集合、对数概率和截断后的实际候选。对于需要[整段序列评分]({{base}}/project/llm-inference/sequence-scoring/)的接口，还要确认交付的是原始模型分布还是经过采样处理后的条件分布。

最后增加并列值、填充列高分、某一片全部被禁和全部候选不可用四项边界。若排名一致但概率不同，优先查分母与合法词表。若只有累计概率截断不符，检查局部候选收集是否提前漏项。把这些条件逐个固定后，再比较每步通信量与合并耗时。
