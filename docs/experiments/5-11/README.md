# 5.11 读完整、只读几条、合并或覆盖

课堂问题是同一本书的八次表态。店员问「最后一次」，分析员问「平均」。请先区分题目的正确答案与完整注意力头原本会给出的读数。

## 复算表格和插图

从仓库根目录执行。下面的第一组命令只需要 Python 3.12 标准库，使用[已保留的九次训练记录](rows.json)。输出目录为新建的临时目录。

```sh
d=$(mktemp -d)
python3.12 tools/make_figs_5_11.py "$d"
cmp "$d/errors.svg" content/book/5-11/figs/errors.svg
```

[汇总脚本](../../../tools/make_figs_5_11.py)按任务、长度、同书次数和指标各打印一行。每行先从三次训练的同组 512 个样本得到三个平均数，再等权平均。显示五位小数，不先对原值做截断。

| 指标 | 分母及目标 |
|---|---|
| mae | 512 题，和题目指定的平均值或末次值比较，平均绝对误差 |
| vs_full | 512 题，和同一次训练得到的完整头读数比较，平均绝对差 |
| tail | 512 题，截断前属于未入选位置的概率之和，再取平均 |

图用 `time` 学生，黄色为 `mae.full`，绿色为 `vs_full.eight`。每一条的长度都按 1 对应 360 个绘图单位计算，极短的条可直接读右侧标签。

## 训练与测试

以下步骤需要安装 PyTorch。跑过的设备为 Apple M6，macOS 27.2.1，Python 3.12.16，PyTorch 2.16.0，CPU 单线程。双精度训练。没有下载外部数据或模型权重，也没有测 GPU 速度。

```sh
d=$(mktemp -d)
python3.12 -m venv "$d/venv"
p="$d/venv/bin/python"
"$p" -m pip install torch==2.16.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" tools/ablate_book_5_11.py "$d/fresh.json"
"$p" tools/make_figs_5_11.py "$d" "$d/fresh.json"
cmp "$d/fresh.json" docs/experiments/5-11/rows.json
```

[训练脚本](../../../tools/ablate_book_5_11.py)不覆盖已有文件。本次同环境下两次运行的完整 JSON 逐字节一致。若更换硬件、框架或随机采样实现，先确认数据生成顺序、同分规则、分差方向以及数值误差，再对照汇总结果。脚本会检查正交覆盖、输出误差界和按键加权递推的逐题一致性。

每个学生只有一个读数头。在 16 行、16 列的内容表上查分。`avg` 训练预测目标书号的平均值，`last` 预测其末次表态，`time` 在末次任务中另学一个正的时间衰减斜率。内容表从零起步，时间项的未变换参数从 −3 起步。使用 Adam 默认动量，学习率 0.08，600 次更新，每次 64 条新生成的 64 格序列，目标号出现八次。训练种子 31、41、59。每组种子下相同训练数据供三种学生使用。`mse` 分别是第 1、100、300、600 次更新前那批的平均平方损失。

每次测试先独立设置随机种子为 1,000 乘长度再加目标出现次数。长度与次数为 64 和 8、512 和 8、512 和 1。测试数据在所有学生和所有读法间重复使用，不能作为独立的九组试卷。每条记录含一个书号和一个随机正负号。先均匀选定问题问哪个书号，再从其他 15 个号填充整条序列，最后无放回选出固定个数的位置替换为目标号。三种学生面对同一条序列时，平均题与末次题的正确答案可能不同。

`full` 全读，`one`、`four`、`eight` 按完整分数排序保留指定项数，同分优先取最近。`first` 只取最高一项，同分取最早。`pool` 每连续八项将分数、数值各自平均后做块间归一化。`recent` 只读最近八项。`by_id` 每个书号保留总数、计数，`weighted` 每次先把它们乘以时间衰减系数。`write` 和 `leaky` 直接按书号覆盖，分别用保留系数 1 和 0.99。最后两种读法完全不使用已学参数。

## 单独重建第 141 题

下面用[随书记录](rows.json)中的参数和测试种子重建该条输入，再只用标量算术和指数函数重算完整头、内容优势和时间惩罚。题号从零起算，选择该题的规则是本次运行中完整头偏离末次答案的绝对值最大。

```sh
"$p" - <<'PY'
import json, math, sys, torch
sys.path.insert(0, "tools")
from ablate_book_5_11 import data

records = json.load(open("docs/experiments/5-11/rows.json"))
r = next(x for x in records["runs"] if x["seed"] == 31 and x["task"] == "time")
test = r["tests"][1]
gen = torch.Generator().manual_seed(test["test_seed"])
q, x, v, mean, last = data(gen, 512, 512, 8)
i = test["worst"]["row"]
row = r["weights"][int(q[i])]
scores = [row[j] - r["slope"]*(511-t) for t,j in enumerate(x[i].tolist())]
m = max(scores)
a = [math.exp(s-m) for s in scores]
pred = sum(z*w for z,w in zip(v[i].tolist(), a)) / sum(a)
assert abs(pred-test["worst"]["pred"]["full"]) < 1e-12
print(i, int(q[i]), int(x[i,-1]), float(last[i]), round(pred, 5))
print(round(row[3]-row[12], 5), round(90*r["slope"], 5))
PY
```

实跑输出为 `141 3 12 -1.0 0.98477` 和 `12.55593 45.42073`。该样本用于解释失效机制，不能代替总体成绩。实验没有训练候选索引器，也没有测试多层语言模型、开放词表、自然语言长文、低精度运行或部署成本。

## 单独改变末次匹配的距离

使用[冻结权重的配对脚本](../../../tools/age_book_5_11.py)，不必重新训练。接着上面的环境执行以下命令。

```sh
"$p" tools/age_book_5_11.py docs/experiments/5-11/rows.json "$d/age.json"
cmp "$d/age.json" docs/experiments/5-11/age.json
```

[距离对照](age.json)使用种子 51104。先抽 512 份长 512 的底稿，目标书号先出现在开头 384 个位置中的七个位置。然后把同一张末次表态放到位置 503、487、463 或 415，替换原来的干扰项。各位置从 0 起算。换距离时，被覆盖的干扰单也随之改变，其余位置不变。同一距离上的两种读法输入完全相同。

每个版本交给三份 C 模型，保持原内容表和斜率。`cap=null` 沿用年龄，`cap=16` 把超过 16 的年龄一律截到 16。`last_mass` 是最后一次匹配分到的平均权重，`mae` 是对末次表态的平均绝对误差。`by_seed` 逐一保存三个种子的结果。每个值来自 512 次读数，再将三份模型的结果等权平均。该实验从错误案例提出问题，只用来定位机制，不作为独立验收结论。
