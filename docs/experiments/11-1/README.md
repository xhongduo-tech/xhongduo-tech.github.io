# 从随机权重训练两层 ViT

从仓库根目录运行。仅复核记录使用 Python 3.12 标准库，读取两份 JSON，按混淆矩阵对角线求正确数、重选验证成绩最高的配置。行是真实类别，列是预测类别，顺序为飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车。

```sh
python3.12 tools/train_book_11_1.py
python3.12 tools/train_book_11_1_scale.py
```

## 完整重跑

使用 [CIFAR-10 官方二进制归档](https://www.cs.toronto.edu/~kriz/cifar.html)。原始测量为 Python 3.12.16、PyTorch 2.16.0、CPU 两线程。运行时保留原归档，程序直接按成员名读取。

```sh
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install torch==2.16.0
data="$D/cifar-10-binary.tar.gz"
curl -fsSL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o "$data"
"$PY" tools/train_book_11_1.py --data "$data" --out "$D/metrics.json"
"$PY" tools/train_book_11_1_scale.py --data "$data" --out "$D/scale.json"
```

归档 SHA-256 为 `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`。脚本按原始二进制记录顺序在每类内编号，从零起算，以下区间不含右端。

| 记录 | 训练集每类 | 验证集每类 | 官方测试集每类 |
|---|---|---|---|
| metrics.json | [0,400) | [400,500) | [0,100) |
| scale.json | [0,400) 及 [500,5000) | [400,500) | [100,1000) |

第二组训练包含第一组训练图，复用同一验证集，使用另一组测试图片。按预设第六轮验证成绩选模型。第一组比较种子 11、12 平均成绩，第二组只用种子 11。两组都用 AdamW，学习率 0.003，权重衰减 0.01，每批最多 64 张。`reversed_changed` 是验证集交错排列后前 100 张中倒置图块顺序导致的改判数。`seconds` 含训练和每轮验证，受其他进程影响，不作性能比较。硬件、数学库及线程变化可能造成数值差异。

执行 `python3.12 tools/make_figs_11_1.py` 将按正文的四个黑白方块重新生成插图。
