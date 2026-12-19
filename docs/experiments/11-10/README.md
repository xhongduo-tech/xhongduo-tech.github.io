# 11.10 · 追踪墨点与小车

从仓库根目录执行。只读已有结果时使用 Python 标准库。输入路径实验没有下载预训练权重，也没有训练或调用能向用户回答问题的模型。小车使用自行定义的离散动力学，不连接硬件。

```sh
python3.12 tools/patches_book_11_10.py
python3.12 tools/motion_book_11_10.py
```

## 实验一　共有多少行受墨点影响

从 [Gemma 4 12B Unified 配置](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/config.json)和 [LLaVA 1.5 7B 配置](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/b234b804b114d9e37bb655e11cbbb5f5e971b7a9/config.json)读取参数。版本、原始配置摘要和各阶段形状在 `patches.json` 中。

```sh
unset PYTHONPATH
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install torch==2.16.0 torchvision==0.29.2 transformers==5.23.0 \
  Pillow==13.0.0 numpy==2.5.5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -B tools/patches_book_11_10.py --out "$D/patches.json"
cmp "$D/patches.json" docs/experiments/11-10/patches.json
```

如已下载两份原始 JSON，可以在命令后面加 `--local 目录`。该目录中使用 `gemma-4-12B-it-config.json` 和 `llava-1.5-7b-hf-config.json` 两个文件名。脚本按原始字节核对 SHA-256，随后通过 Transformers 内置类读取，不运行远程代码。

`raw` 依次记录单张图 16 像素切块后形状、两张图合并和补齐后的形状、单张有效行数和两张图不同的行数。`direct` 记录 Gemma 4 Unified 原尺寸视觉入口输出形状、受影响行数和变化的原始通道数。第一轮关闭缩放，70 个预留位置中只有 49 个有效。另开缩放，在 `resized` 记录正方形每边格数及实际有效数。

`tower` 是缩小后的另一条路径，保留 14 像素切块和 336 边长，CLIP 视觉塔改为 2 层、4 头、宽 64、前馈中间宽 128，投影到 96 维。依次记录含汇总行的入口形状、变化的图块数、选中层去掉汇总行后的形状及变化数、投影后形状及变化数。两条路径都使用 0 到 1 强度，未套用各自实际推理的完整预处理。初始化种子 1110，直接入口的位置表以标准差 0.02 的正态分布填充。只要一行中任一分量差的绝对值超过百万分之一，就计为变化。比较的是结构中的信息传播，不评估真实模型精度或运行速度。

## 实验二　拟合变化并预测六步动作

```sh
"$PY" -B tools/motion_book_11_10.py --out "$D/motion.json"
cmp "$D/motion.json" docs/experiments/11-10/motion.json
```

`motion.json` 的 `fits` 保存两组速度记录、最小二乘系数与设计矩阵的秩。训练位置固定为 12，速度从 6 到 12。每个速度下，第一组重复加速三次，第二组依次减速、保持、加速。求解系数舍入至八位小数，零附近的末位符号可能因数值库而异。

`cases` 包含四个起点、三种速度、四条按键计划的笛卡尔积。每一条轨迹都从给定起点开始，后续六步沿各自预测继续。每步记录位置与速度。`truth` 按模拟器真值，`push_only` 只学过加速，`varied` 学过三个键，`known_wall` 在第三种动作都覆盖的拟合模型外加模拟器的真实挡板规则。报告里的相同数与平均绝对误差只看位置。正文另查同时满足位置和速度的条数。

`python3.12 tools/make_figs_11_10.py` 根据留档结果重建两张 SVG，会覆盖同名文件。

## 进阶实验　同一块内改变墨点的位置

沿用实验一的环境。第一行只读记录，后两行使用实验一的 PY 与 D，可将 --local 目录附在第二行末尾，沿用实验一的 Gemma 配置。未指定本地目录时只下载该配置并检验摘要。

```sh
python3.12 tools/collisions_book_11_10.py
"$PY" -B tools/collisions_book_11_10.py --out "$D/collisions.json"
cmp "$D/collisions.json" docs/experiments/11-10/collisions.json
```

固定随机种子 1110。cells 列出 64 个点所在的行列，从 0 开始。其余列是每张图在对应表示下的分组编号。raw 使用原始图块，数字列表示每边按几格取均值，embedded 表示随机入口逐行投影后乘一万取整。组号只在同一列内部有意义。浮点差异可能改变分组编号的排序，跨平台应先看哪些样本被归到同组，再核对报告的各项上限。位置固定，不使用预训练权重，也不测试问答正确率。
