---
title: 手算一个注意力头，验证因果掩码
date: 2026-12-14
status: done
summary: 改变查询位置、缩放和掩码，观察四个 token 的权重，再逐步核对增量解码与完整前向的结果。
stack: [Python, NumPy]
tags: [attention, KV cache]
chapters: ["1.1", "5.2", "9.2"]
math: true
ran: Python 3.12 · NumPy 2.3.5
lab:
  predict:
    question: "位置 1 对四个位置的打分依次是 1、2、1、3。开启因果掩码后，谁的权重最大？"
    choices: ["位置 1", "位置 3"]
    answer: 0
    explain: "位置从 0 开始编号。查询 1 只能看到前两项，位置 3 的原始分数再高，掩码后权重也为零。"
  order: 3
  topic: llm-inference
  related: attention-kernels
  minutes: 25
  source: "1706.03762"
---
## 先预测，再切换

沿用[两位读者给四本书打分]({{base}}/book/1-1/s3/)时的四行数字。这次让每个位置都当一回读者，拿自己的数字去匹配其他位置。

给四个位置编号 0、1、2、3。把这四个位置的向量同时用作 Q、K 和 V。为方便手算，省略投影，所有向量只有两维。真实模型可以分别学习三套投影。

| 位置 | 向量 | 与位置 1 的点积 |
| --- | --- | --- |
| 0 | (1, 0) | 1 |
| 1 | (1, 1) | 2 |
| 2 | (0, 1) | 1 |
| 3 | (2, 1) | 3 |

如果查询来自位置 1，位置 3 得分最高。因果模型在位置 1 只能看到位置 0 和 1。先猜猜哪个位置最终会得到最大的权重？

{{widget:attention|开启因果掩码和缩放，位置 1 的四个权重约为 0.330、0.670、0、0。输出向量约为 (1.000, 0.670)。}}

1. 关闭因果掩码，位置 3 的得分最高，第一维输出升到 1 以上。未来信息已经影响了当前位置。
2. 恢复因果掩码，关闭缩放。位置 1 的权重升至约 0.731。把它和[论文中的缩放推导]({{base}}/article/scaled-attention/)对照起来。
3. 把查询改成位置 0，保留掩码。这里只有一个可见位置，无论怎样缩放，输出都等于第一个值向量。

## 用 NumPy 复算

拿第 1 行做对照。先屏蔽不可见的键，再对剩余分数归一化。若先做 softmax、再把未来位置改成 0，保留下来的权重之和通常会小于 1。

```python
import numpy as np
x = np.array([[1., 0.], [1., 1.], [0., 1.], [2., 1.]])
i = 1
scores = x[i] @ x.T / np.sqrt(x.shape[1])
scores[i+1:] = -np.inf
weights = np.exp(scores - scores.max())
weights /= weights.sum()
print("权重", weights.round(3))
print("输出", (weights @ x).round(3))
```

```output
权重 [0.33 0.67 0.   0.  ]
输出 [1.   0.67]
```

## 缓存让掩码变成长方形

现在前两个位置已经算完，缓存里有位置 0 和 1 的键和值。一次追加两个 token，要计算的位置为 2 和 3。查询只剩两行，键却有四行。局部行号 0 对应绝对位置 2，应该允许它看到前三个键。直接在 $2×4$ 表上取普通下三角，会错误地只留下一个键。

下面把完整前向作为基准，先比较分块追加，再比较逐 token 追加。代码用切片模拟已驻留的 K、V，省去真正的缓存管理。

```python
import numpy as np
x = np.array([[1., 0.], [1., 1.], [0., 1.], [2., 1.]])
def read(start, end):
    score = x[start:end] @ x[:end].T / np.sqrt(2)
    visible = np.arange(end) <= np.arange(start, end)[:, None]
    score[~visible] = -np.inf
    w = np.exp(score - score.max(axis=1, keepdims=True))
    return (w / w.sum(axis=1, keepdims=True)) @ x[:end]

full = read(0, 4)
np.testing.assert_allclose(read(2, 4), full[2:])
np.testing.assert_allclose(np.vstack([read(i, i+1) for i in range(4)]), full)
print(full.round(3))
```

```output
[[1.    0.   ]
 [1.    0.67 ]
 [0.599 0.802]
 [1.662 0.916]]
```

**验收练习**　把查询的绝对位置 `np.arange(start, end)` 改成局部位置 `np.arange(end-start)`。第一个断言就会失败。还原后，把最后一行向量换成 (20, 10)，前 3 行输出应该保持不变。

本实验只有一个头，没有 dropout，也没有位置编码。接入真实缓存时，位置编码和掩码要使用一致的位置。下一步可以用[缓存容量笔记]({{base}}/article/kv-cache-arithmetic/)估算保存这些键和值的成本。

## 从算出分数到解释分数

如果你第一次做这个实验，试着用一句话教别人算出位置 1 与位置 3 的点积。只说结果是 3，读者知道怎样算下一题吗？把这句话带到 [RLHF 第一课]({{base}}/book/8-3/s1/)，看看老师怎样用一对回答教助手解释计算过程。
