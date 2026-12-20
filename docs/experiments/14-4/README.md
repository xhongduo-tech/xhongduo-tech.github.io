# 14.4 六格账单与并行填空

使用 [8.6 的书卡划分](../../../tools/rlvr_book_8_6.py)，重新训练两个 42,036 参数的两层 Transformer，每层四头、宽度 48。题面四项为两组单价与数量。目标依次是图解分、加号、练习分、等号、总分与结束标记。0 至 32 各占一格，加号、等号、结束标记、掩码的编号依次为 33、34、35、36。模型只预测前 36 类。所有六个位置都参与训练，没有硬性预填分隔符。

在仓库根目录使用 Python 3.12.16 与 PyTorch 2.16.0，CPU 单线程、FP32。输出须为新文件，临时目录用来保留复跑结果。

```sh
d=$(mktemp -d)
python3.12 tools/mask_book_14_4.py "$d/results.json"
python3.12 tools/make_figs_14_4.py
```

[训练和测试脚本](../../../tools/mask_book_14_4.py)使用 17、29、43 三个种子。每对模型同初值、同批次，均从 300 题中有放回抽样，每批 64，AdamW 学习率 0.003，裁剪梯度范数至 1，更新 900 次。相同步数下每步工作量和监督位置数不同。测试重复使用相同的 100 道留出题，交换两项后的等价题可能分到两边。只能据此讨论此范围内的组合和这套固定长度任务。

自回归模型读四项题面与右移后的金标准前缀，六个预测位置都计算交叉熵。生成时贪心选词，按层缓存键值，逐步断言末位所有分数与重算完整前缀接近。掩码模型看完整题面和部分遮挡的六格账单。独立为每张账单等概率抽 1 至 6 个遮挡位置数 m，再均匀取相应大小的子集。为每张账单把被遮位置交叉熵求和除以 m，再在批内平均。这是离散掩码数的教学目标。脚本没有估计整串似然。

[原始记录](results.json)中 `causal` 是使用缓存的自回归，`left` 是双向网络每次只填最左空位，`1`、`2`、`3`、`6` 表示双向网络每轮按最大词元概率从高到低确认的空格数。每格贪心选一个符号，已确认位置不回退。一次只填一格也需重算整张表。`exact` 是整张账单答对数，`total_correct` 只看第五格，`valid` 只查数字和分隔符位置。`by_slot` 是各格答对数，`exact_mask` 按同一题序存 0/1。`pairs` 为每轮填两格时第一题的三步记录。

计时前各方法先完整生成一次，之后交替正序和反序，共十三轮，每轮每个方法连续跑五个百题批次，记录平均每批毫秒。`median_ms` 对每个种子的十三个读数取中位数。正文再取三个种子中位数的中位数。时间含 Python 调度与模型计算，不含训练、准备数据、外部请求或评分。[检查与制图](../../../tools/make_figs_14_4.py)读取仓库里的原始结果。复跑时单独比较计时以外的字段，硬件、软件和同时运行的负载都会影响结果。

## 第二次运行

[复测记录](repeat.json)用相同脚本从头训练，复测时机器上还有其他任务。下列代码逐个核对全部非计时字段，包括题目顺序、各格得分和每题命中标记，再打印两次测量的中位数。可在仓库根目录执行。

```python
import json
from statistics import median
from pathlib import Path

def read_run(name):
    record = json.loads((Path("docs/experiments/14-4") / name).read_text())
    rows = [r["metrics"] for r in record["runs"]]
    for key in ("causal", "left", "1", "2", "3", "6"):
        for row in rows:
            times = row[key].pop("ms")
            assert median(times) == row[key]["median_ms"]
        print(name, key, median(row[key].pop("median_ms") for row in rows))
    return record

assert read_run("results.json") == read_run("repeat.json")
```
