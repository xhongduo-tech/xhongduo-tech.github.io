# 13.1 查表、拒答与选项顺序

2026 年 12 月 19 日在 CPU 上完成。模型为 [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)，脚本见 [eval_book_13_1.py](../../../tools/eval_book_13_1.py)。模型文件的校验值沿用 [12.4 的清单](../../../tools/eval_book.py)。

## 先验算已保存的答卷

从仓库根目录执行。只用 Python 3.12 标准库，无需网络。每次核对 400 条记录的题号、选项、金标、资料、候选分数和选择，再按组和题型汇总。`correct` 是给出正确值，`wrong` 是给出错误值，`proper` 是恰当拒答，`miss` 是参考库有值却拒答。

```bash
for name in results shift-1 shift-2; do
  python3.12 tools/eval_book_13_1.py --report --out "docs/experiments/13-1/$name.json"
done
```

## 重新训练

实测使用 Python 3.12，PyTorch 2.16.0 和 Transformers 5.27.1。首次运行需要下载模型。下列命令使用新的输出文件名，重复运行前另取文件名。若已缓存模型，可用 `--offline`，自选缓存目录用 `--cache`。

```bash
python3.12 -m venv .venv-13
source .venv-13/bin/activate
python -m pip install torch==2.16.0 transformers==5.27.1 requests
for n in 0 1 2; do
  python tools/eval_book_13_1.py --rotation "$n" --out "replay-$n.json"
done
```

首次试验只做原序。发现没有选 B 后，增加两次换序检查，原序也独立重跑一次，400 条记录逐项一致。每次重跑都重新训练，训练集和随机种子不变。不同软硬件环境可能带来数值差异。

- 模型使用 FP32，CPU 两线程。只更新最后一块的 3,540,096 个参数。输出只取带前导空格的 A、B、C、D 对应的四行，输出嵌入固定，交叉熵只在四类上计算。按未舍入分数取最大项，保存到小数点后七位。
- 每组训练 120 题，批量 8，3 轮共 45 步，AdamW 学习率 0.0001，权重衰减 0，梯度范数上限 1。模型随机种子 0，题目生成种子为训练 61、测试 34，训练顺序种子 75。每组开始时恢复初始权重并重建优化器。甲的输入都有资料，乙把下标为 4 的倍数的 30 题换为无资料、标签 D。乙同时少见 30 道正例。
- 训练键名采用 Practice，测试键名为论文简称或 Orchid 编号。20 个首次提交年份的依据逐条存在 `source`，取 arXiv 首次提交年份。其余为虚构数据，40 个架号、20 个来源编号、20 个不存在的记录。模拟来源题只测编号。关闭检索时资料统一为 `none`，开启后按键精确查表，故缺失标志清晰且命中记录没有噪声。
- 换序只循环左移测试的前三个候选，D 始终是未知。下表每格依次是具体值正确、具体值错误、有值却拒答、恰当拒答。三个顺序的结果共享同一百道题。

| 训练与检索 | 原序 | 左移一格 | 左移两格 |
| --- | --- | --- | --- |
| 甲关 | 29 / 71 / 0 / 0 | 27 / 73 / 0 / 0 | 24 / 76 / 0 / 0 |
| 甲开 | 30 / 70 / 0 / 0 | 25 / 75 / 0 / 0 | 24 / 76 / 0 / 0 |
| 乙关 | 0 / 0 / 80 / 20 | 0 / 0 / 80 / 20 | 0 / 0 / 80 / 20 |
| 乙开 | 15 / 21 / 44 / 20 | 10 / 25 / 45 / 20 | 11 / 27 / 42 / 20 |

甲开检索有 79/80 道有记录的题三次都选同一字母。原序下，查到记录就选 A，查不到选 D，可得 50 分。直接从记录读取真实字段可得 100 分。此处模型表现不及简单规则。四分类错误率无法替代开放式生成中的事实核查，分数也没有经过置信度校准。

## 自行检查字母与内容是否一致

在仓库根目录运行下段 Python。输出应为 79 和 0。第一项统计三次字母相同的题，第二项统计三次所选内容相同的题。

```python
import json
from pathlib import Path

runs = []
for name in ("results", "shift-1", "shift-2"):
    data = json.loads(Path(f"docs/experiments/13-1/{name}.json").read_text())
    runs.append({r["id"]: r for r in data["records"]
                 if r["arm"] == "answer" and r["retrieve"] and r["kind"] != "missing"})
same_letter = same_value = 0
for i in range(80):
    rows = [run[i] for run in runs]
    same_letter += len({r["chosen"] for r in rows}) == 1
    same_value += len({r["options"]["ABCD".index(r["chosen"])] for r in rows}) == 1
print(same_letter, same_value)
```
