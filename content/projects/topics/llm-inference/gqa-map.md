---
title: 分组注意力的四个头，应该共用哪两份缓存
summary: 在真实 PyTorch 算子上交换键值头的展开顺序，构造均值完全相同却有两个头错误的反例。再用存储地址和设备分配表分清计算时展开与常驻缓存复制。
points:
  - 逐头核对连续分组与交错排列
  - 实测展开视图何时变成独立存储
  - 按每个分片的实际依赖估算缓存副本数
src: "[PyTorch 2.8 SDPA 分组查询](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) · [PyTorch 2.8 注意力实现](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/attention.cpp) · [Transformers 4.57.3 的 Llama repeat_kv](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py) · [reshape 的复制条件](https://docs.pytorch.org/docs/2.8/generated/torch.reshape.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/memory-ledger, llm-inference/causal-corner, llm-inference/parallelism, ai-servers/mapped-weights]
tags: [分组查询注意力, GQA, KV cache, 张量并行, 布局]
---

## 合并之后均值一样，逐头比较却错了

更换注意力后端后，一组请求的最终预测出现偏差。排查到某一层，四个查询头的注意力输出均值与参考完全相同，最小值、最大值和直方图也都一致。把结果按头编号打印出来，才发现中间两个值换了位置。

分组查询注意力让多个查询头共用一个键头和一个值头。知道查询头数和键值头数，可以算出每一组的大小。要让算子与权重契合，还需要知道每个查询头实际属于哪一组。输入形状相容并不意味着这张对应表就对了。

## 让每一组有一个清晰的数值指纹

先采用 Transformers 4.57.3 中 Llama 的 `repeat_kv` 约定。四个查询头、两个键值头，查询头 0 与 1 共用键值头 0，查询头 2 与 3 共用键值头 1。按原始头依次展开，得到 [0, 0, 1, 1]。若简单把整组复制一次拼在后面，就变成 [0, 1, 0, 1]。

{{fig:gqa-route|两种布局都给出四个位置，每个键值头也都被使用两次。第二种布局的查询头 1 和 2 取到了错误的值序列。}}

给键和值各三个位置。全部查询与键置为零，让每个位置等权。第一组值为 2、4、6，平均 4。第二组值为 20、40、60，平均 40。现在输出里的每个 4 和 40 都能直接定位到自己的来源。

以下用 Python 3.12.16 和 PyTorch 2.8.0 在本机 CPU 上实跑。对 `enable_gqa=True` 显式选择数学实现，再与两种手工索引对照。2.8 文档把 GQA 标为实验特性，并对设备与后端列出了限制。本机这条 CPU 数学路径实测可运行，其他构建应先测试支持情况，不能据此推断目标加速设备能使用特定融合内核。

```bash
python - <<'PY'
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from torch.nn.attention import sdpa_kernel, SDPBackend

q = torch.zeros((1,4,1,1), dtype=torch.float64)
k = torch.zeros((1,2,3,1), dtype=torch.float64)
v = torch.tensor([2.,4.,6.,20.,40.,60.], dtype=k.dtype).view_as(k)
with sdpa_kernel(SDPBackend.MATH):
    reference = sdpa(q, k, v, enable_gqa=True)
for idx in ([0,0,1,1], [0,1,0,1]):
    result = sdpa(q, k[:,idx], v[:,idx])
    print(idx, result.flatten().tolist(), torch.equal(result, reference))
print("两种排列的均值", reference.mean().item(), result.mean().item())

torch.manual_seed(40)
q = torch.randn(2,8,4,16, dtype=torch.float64)
k, v = torch.randn(2,2,2,4,16, dtype=torch.float64).unbind()
with sdpa_kernel(SDPBackend.MATH):
    g = sdpa(q,k,v,enable_gqa=True,is_causal=True)
parts = [sdpa(q[:,4*i:4*i+4], k[:,i:i+1], v[:,i:i+1], is_causal=True) for i in range(2)]
torch.testing.assert_close(g, torch.cat(parts,dim=1), atol=1e-12, rtol=0)
print("随机输入逐组匹配", tuple(g.shape))
PY
```

```output
[0, 0, 1, 1] [4.0, 4.0, 40.0, 40.0] True
[0, 1, 0, 1] [4.0, 40.0, 4.0, 40.0] False
两种排列的均值 22.0 22.0
随机输入逐组匹配 (2, 8, 4, 16)
```

两个输出的均值恰好都是 22。只有连续展开与这里的参考一致。后半部分改用随机张量，形状依次为批、头、序列、头维。八个查询头配两组键值，每组四个查询头。分别取出每组独立执行注意力，再拼成完整头序列，与一次分组调用在绝对容差内核对。

两个测试分别排除了不同问题。等权输入对值头的排列特别敏感，却不能检查键头，因为所有键都相同。随机输入同时使用了不同的键与值，还带有方阵因果掩码。验收时要保留两组，先用能读懂的数定位，再用真实变化的输入复核。

## 展开看起来免费，合并时呢

分组布局可以先插入一个长度为 1 的维度，再用 `expand` 把它扩展到每组的查询头数。多个逻辑位置此时可以指向相同存储。把键值头和分组内编号合并成一个维度时，能否继续共享取决于底层步幅能否表达新的顺序。

保持四个查询头，分别从一、二、四个键值头开始。每组有三个 `int64` 元素，只用整数方便观察实际存储。程序检查展开后的张量与再次合并后的张量是否仍然复用最初的存储地址，同时与逐个重复的参考核对数值。

```bash
python - <<'PY'
import torch

for groups in (1, 2, 4):
    x = torch.arange(groups*3).reshape(1, groups, 3, 1)
    view = x[:, :, None].expand(1, groups, 4//groups, 3, 1)
    flat = view.reshape(1, 4, 3, 1)
    reference = x.repeat_interleave(4//groups, dim=1)
    assert torch.equal(flat, reference)
    def native(t):
        return t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    print(groups, "展开仍共享", native(view), "合并后共享", native(flat),
          "字节", flat.untyped_storage().nbytes())
PY
```

```output
1 展开仍共享 True 合并后共享 True 字节 24
2 展开仍共享 True 合并后共享 False 字节 96
4 展开仍共享 True 合并后共享 True 字节 96
```

只有一个键值头时，四组都可以用同一个零步幅访问它。四个键值头时，原本就不需要重复。本机中间一组却在合并后变成独立的 96 字节存储。原始两组只有 2 × 3 × 8 = 48 字节。目标顺序的起始偏移依次是 0、0、3、3，连续差分为 0、3、0，单一头维步幅表达不了它。

{{fig:gqa-strides|当两个原始键值头各重复两次时，展开后的地址偏移不能用一个恒定差值表示。示例中的 reshape 在这里产生了新的密集存储。}}

这段程序只描述选定张量操作的临时结果。融合算子可以直接根据查询头编号定位键值组，不一定显式创建展开后的数组。即使前向临时分配了更大的连续块，也不能由此推断整个服务把常驻 KV 缓存保存成了四份。要把调用前后仍然存活的缓存和调用期间的工作空间分别测量。

## 每张卡都坚持本地读取时，需要几份副本

设模型有 16 个查询头、4 个键值组、32 层、头维 128。一条请求已经缓存 4096 个位置，每个元素 2 字节。单个键值组在全部层的容量为 2 × 32 × 4096 × 128 × 2 = 64 MiB，开头的 2 表示键和值。四组完全无重复时共 256 MiB。

现在做一个明确的布局推演。每个查询头分配到一张设备，设备为它需要的每个键值组保存一份完整的本地缓存，不做跨设备远程读取，也不进一步切分序列或头维。比较按连续编号切分与按编号轮转两种分配。

```python
def partition(heads, groups, ranks, striped):
    assert heads % groups == heads % ranks == 0
    local = [[] for _ in range(ranks)]
    for q in range(heads):
        dst = q%ranks if striped else q//(heads//ranks)
        local[dst].append(q)
    owners = [sorted({q//(heads//groups) for q in row}) for row in local]
    per_group = 2*32*4096*128*2
    total = per_group * sum(map(len, owners))
    return owners, total // 2**20

for p in (2,4,8):
    for striped in (False,True):
        print(p, striped, *partition(16,4,p,striped))
```

```output
2 False [[0, 1], [2, 3]] 256
2 True [[0, 1, 2, 3], [0, 1, 2, 3]] 512
4 False [[0], [1], [2], [3]] 256
4 True [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]] 1024
8 False [[0], [0], [1], [1], [2], [2], [3], [3]] 512
8 True [[0, 2], [0, 2], [0, 2], [0, 2], [1, 3], [1, 3], [1, 3], [1, 3]] 1024
```

四张设备连续切分，恰好每张卡处理一个完整组，合计 256 MiB。改成轮转，每张卡都要读四组，合计 1024 MiB。八张设备连续切分，每个键值组跨两张卡，每张只保存一组，集群仍然需要 512 MiB。增加切分数量并不保证总缓存容量不变。

真实引擎可能在读取前交换键值、使用不同头布局，或对头数与并行度设置专门约束。上面只计算给定策略的有效载荷，不包含页面取整、缓存元数据和分配器余量。实际选型时要求每个并行进程给出本地查询头到全局键值头的映射表，再逐项核对真实缓存形状和分配量。

## 什么结果才允许切换后端

先用确定性值头检查每个输出位置的来源，再用随机输入验证逐组参考。换到多设备，按全局查询头编号还原结果，确认输出投影接收的列顺序也一致。若加载权重时做过头重排，必须连同对应的投影和分组映射一起解释，不能仅凭布局外观判错。

最后记录同一请求在增加上下文前后的常驻增量、单次注意力峰值和跨设备传输。逐头参考错了，先查映射。参考正确却有瞬时额外内存，检查展开和连续化。常驻量随并行度异常上涨，再回到每张设备真正保留了哪些键值组。
