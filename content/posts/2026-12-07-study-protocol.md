---
title: 每天 5 小时：一份可执行的学习协议
date: 2026-12-07
tags: [meta, learning]
summary: 4 小时学、1 小时练、每周 5 天——以及落后时该怎么办。
---
## 一天的结构

| 时段 | 时长 | 做什么 |
| --- | --- | --- |
| 学习块 1 | 2 × 50 min | 读 / 看，并当场写下 3 句自己的话 |
| 休息 | 20 min | 离开屏幕 |
| 学习块 2 | 2 × 50 min | 继续新知识点；遇到公式先写维度再推导 |
| 动手 / 复盘 | 60 min | 做章末实验，或把今天的内容用代码验证一遍 |

## 三条硬规则

1. **先回忆，后查阅。** 合上页面，用自己的话复述，再对答案。
2. **公式必须配代码。** 推导完立刻用 NumPy / PyTorch 数值验证，例如：

   ```python
   import torch
   x = torch.randn(4, 8, requires_grad=True)
   y = torch.softmax(x, dim=-1)
   # 手推的雅可比：diag(y) - y y^T
   J_manual = torch.diag(y[0]) - torch.outer(y[0], y[0])
   J_auto = torch.autograd.functional.jacobian(lambda v: torch.softmax(v, dim=-1), x[0])
   assert torch.allclose(J_manual, J_auto, atol=1e-6)
   ```

3. **落后了就压缩，不要堆积。** 每周五留 1 小时补账；补不完的，优先丢掉标了 `~` 的深水区，之后再回头。

## 周与月的节奏

- **周五**：复盘 + 补账。回答「这周我真正能讲清楚的 5 个概念是什么」。
- **月末**：写一篇 300–800 字的总结文章，发布到本站。
- **每个 Part 结束**：做该 Part 的最后一个实验，并 [导出进度备份](/about/#backup)。

## 如果只能记住一件事

> 每天的目标不是「学完 N 个知识点」，而是 **明天的我，能比今天多讲清楚一件事**。
