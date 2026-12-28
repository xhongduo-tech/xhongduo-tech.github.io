---
title: 接着解码两个词元，因果三角形该对齐哪一角
summary: 在五个键上只重算末尾两条查询。让所有注意力分数相同，直接手算左上与右下两种三角形的输出，再核对 PyTorch 两个注意力接口的布尔约定。
points:
  - 根据查询和键的实际位置定义可见性
  - 逐列对照完整预填充和增量结果
  - 检验环形存储与未使用槽位
src: "[PyTorch 2.8 缩放点积注意力](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) · [右下对齐的因果偏置](https://docs.pytorch.org/docs/2.8/generated/torch.nn.attention.bias.causal_lower_right.html) · [MultiheadAttention 的布尔掩码](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MultiheadAttention.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/padding-mask, llm-inference/rope-window, llm-inference/packed-boundaries, llm-inference/cache-fork]
tags: [注意力, 因果掩码, SDPA, 增量推理, KV cache]
---

## 跑完整句时，两个方向刚好相同

先把五个词元一次交给模型，输出正确。保留前三个位置的键和值，再把最后两个词元作为一小块送进去，同一层注意力的结果却变了。检查代码，两个入口都指定了「因果」，为什么还会看到不同的历史？

在完整预填充里，查询、键都覆盖位置 0 到 4，因果矩阵是一个正方形。第 i 行只能看到编号不大于 i 的列。上边和左边从零开始，右边和下边同时结束。采用左上角或右下角作为对齐基准，得到相同的下三角形。只测试完整序列，无法区分两种约定。

现在切掉已经计算过的三条查询，保留全部五个键。剩下两行真正的查询位置是 3 和 4。它们应该分别看见四列和五列。若还是把矩阵局部行号 0 和 1 当作查询的时间位置，就会变成只看一列和两列。两种结果都没有看见未来，但后一种丢掉了已经合法可见的历史。

{{fig:causal-corners|左侧对齐局部行号，右侧对齐全局位置 3 和 4。绿色格子表示该键可以参与当前行的注意力，灰色表示屏蔽。}}

## 把错误直接变成两个平均数

令所有查询和键都是标量零，五个值依次是 2、4、6、8、10。这样任何允许参加计算的位置都有相同的点积，归一化后各占同样的权重。全部五行的参考结果依次是 2、3、4、5、6。末尾两行应为 5 和 6。若得到 2 和 3，已经能看出读的是开头两行的可见范围。

以下用 Python 3.12.16 和 PyTorch 2.8.0 在 CPU 上运行。`scaled_dot_product_attention` 简写为 SDPA。根据该版本的 API 契约，非方阵时 `is_causal=True` 采用左上对齐的因果偏置。另一个入口 `causal_lower_right` 则根据列数减行数的偏移，从右下角对齐。

```bash
python - <<'PY'
import torch
from torch.nn.functional import scaled_dot_product_attention as attention
from torch.nn.attention.bias import causal_lower_right

q = k = torch.zeros((1,1,5,1), dtype=torch.float64)
v = torch.tensor([2.,4.,6.,8.,10.], dtype=q.dtype).view_as(k)
full = attention(q, k, v, is_causal=True)

for size in (1,2,5):
    tail = q[..., -size:, :]
    allowed = torch.arange(5)[None, :] <= torch.arange(5-size, 5)[:, None]
    wrong = attention(tail, k, v, is_causal=True)
    explicit = attention(tail, k, v, attn_mask=allowed)
    lower = attention(tail, k, v, attn_mask=causal_lower_right(size, 5))
    torch.testing.assert_close(lower, explicit)
    torch.testing.assert_close(explicit, full[..., -size:, :])
    show = lambda y: [round(v, 3) for v in y.flatten().tolist()]
    print(size, show(wrong), show(lower))
PY
```

```output
1 [2.0] [6.0]
2 [2.0, 3.0] [5.0, 6.0]
5 [2.0, 3.0, 4.0, 5.0, 6.0] [2.0, 3.0, 4.0, 5.0, 6.0]
```

每行先给出本次保留的查询数，再给出左上和右下对齐的结果。程序另外显式比较查询和键的位置，构造逐元素布尔掩码，同时与右下偏置以及完整参考的尾部核对。

只有最后一条查询时，错误方式返回 2，说明它只读取了第一列。若单步解码的键已经严格限定为历史加当前、没有其他序列、没有未使用槽位，也没有滑动窗口或额外约束，这条查询确实可以直接读取全部列。把这一优化扩展到一次解码两个词元，第一行就可能看到第二行尚未发生的内容。

## 同一个 True，两个入口相反

写出正确的可见矩阵后，还要把它翻译成目标接口的输入。PyTorch 2.8 的 SDPA 布尔掩码里，True 表示可以参与注意力。`MultiheadAttention` 的二值 `attn_mask` 里，True 表示不允许参与。把同一个张量从第一段程序直接传给第二个入口，会把每个位置的含义反过来。

下面把多头注意力简化成单头单维，关闭偏置，将输入和输出投影都设为恒等。输入内容保持相同，只在传递掩码时取反。除了结果，还要核对返回权重中真正大于零的格子。因为可见位置分数完全相同，本例每个合法位置都应有正权重。

```bash
python - <<'PY'
import torch
from torch.nn import MultiheadAttention

layer = MultiheadAttention(1, 1, bias=False, batch_first=True)
with torch.no_grad():
    layer.in_proj_weight.fill_(1.)
    layer.out_proj.weight.fill_(1.)
    q = torch.zeros(1,2,1)
    k = torch.zeros(1,5,1)
    v = torch.arange(2.,12.,2.).reshape(1,5,1)
    allow = torch.arange(5)[None,:] <= torch.tensor([[3],[4]])
    out, weights = layer(q, k, v, attn_mask=~allow)
    print(out.flatten().tolist())
    print((weights[0] > 0).int().tolist())
    assert torch.equal(weights[0] > 0, allow)
PY
```

```output
[5.0, 6.0]
[[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
```

如果采用浮点加性掩码，语义又不同。被允许的位置加零，被排除的位置可按接口约定加负无穷。直接把 True 和 False 转成 1.0 和 0.0 只会改变相对分数，没有真正移除任何键。若一行所有位置都被排除，应先明确它是需要跳过的填充行还是输入错误，以及后端如何定义该行输出，避免依赖偶然的数值行为。

## 连续尾部的假设一旦失效

设查询数 L，键数 S，键按时间连续排列，查询正好与最后 L 个键对应。第 i 行的真实位置是 `S - L + i`，所以允许列 j 的条件是 `j <= S - L + i`。右下对齐成立依赖这几个条件。在[环形缓存]({{base}}/project/llm-inference/rope-window/)中，物理列可能已经重新排列。静态分配的缓存也可能把尚未写入的空间一起交给算子。

{{fig:causal-slots|上面是排列为 4、0、1、2、3 的五个物理槽，下面是保留两个空位的七槽缓存。对查询 3，两者都应精确取得位置 0 到 3。}}

下面直接为每个槽保存逻辑位置，未使用的槽表示为 `None`。依次检查连续键、循环后乱序的键和预分配空槽。程序只依赖 Python 标准库。

```python
def visible(keys, queries):
    return [[int(k is not None and k <= q) for k in keys] for q in queries]

for keys in ([0,1,2,3,4], [4,0,1,2,3], [0,1,2,3,4,None,None]):
    mask = visible(keys, [3,4])
    print(keys, mask)
    print([[pos for pos, allow in zip(keys,row) if allow] for row in mask])
```

```output
[0, 1, 2, 3, 4] [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
[[0, 1, 2, 3], [0, 1, 2, 3, 4]]
[4, 0, 1, 2, 3] [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
[[0, 1, 2, 3], [4, 0, 1, 2, 3]]
[0, 1, 2, 3, 4, None, None] [[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0]]
[[0, 1, 2, 3], [0, 1, 2, 3, 4]]
```

第二组的第一行应排除物理列 0，因为那里装的是未来位置 4。一个简单的右下三角形却会保留物理列 0，排除最后一列中的位置 3。第三组如果把宽度 7 当成实际有效长度，偏移会多出两格。即使把空槽里的值向量清成零，它们也可能参与归一化，稀释其他列的权重。

实际系统还应按序列标识、窗口左边界和位置范围一起判断。若后端已经通过页表与有效长度隐式表达了这些条件，应用层需要验证后端看到的映射，未必需要额外构造一个巨大的显式矩阵。

## 给注意力内核做一组最小回归

先用全部分数相等的输入，保留一条查询、末尾两条和全部查询三个形状。逐一对照独立位置掩码和完整参考的对应行。再给每一列一个不同的值向量，故意交换物理列，连同它的键、值和位置一起移动。恢复的结果应该在容差内不变。

最后换真实后端、精度和分块配置，保留各行有权访问的列数、实际查询位置、缓存中的有效长度和第一处分歧。若同一组列下结果仍不符，再检查投影、缩放、数值精度和归约顺序。先回答「该看见哪些键」，能避免把一次完整的坐标错位归结为浮点误差。
