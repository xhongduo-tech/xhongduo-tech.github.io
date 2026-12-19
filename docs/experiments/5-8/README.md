# 5.7 与 5.8 的复算

实测环境为 Apple M6、macOS 27.2.1、CPython 3.12.16、NumPy 2.5.5、PyTorch 2.16.0、Transformers 5.23.0。只用 CPU 单线程、FP32。请从仓库根目录开始，把语料、映射文件和训练断点留在站点之外。下面的最后两步将汇总指标和图写入临时目录，方便和仓库逐项比较。

```bash
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install numpy==2.5.5 torch==2.16.0 transformers==5.23.0
mkdir "$work/data"
curl -fL --retry 3 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o "$work/data/input.txt"
curl -fL --retry 3 https://cdn-datasets.huggingface.co/nlp/datasets/openwebtext/openwebtext-10k.tar.xz -o "$work/data/subset.tar.xz"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$py" tools/train_book_5_8.py "$work/data" "$work/run" --dataset play
"$py" tools/train_book_5_8.py "$work/data" "$work/run" --dataset web
"$py" tools/train_book_5_8.py "$work/data" "$work/run" --extend
"$py" tools/make_figs_5_7.py "$work/data" "$work/run" --output "$work/result"
"$py" tools/make_figs_5_8.py "$work/data" "$work/run" --output "$work/result"
```

只重画已有记录的图可用 `python tools/make_figs_5_7.py --plot` 和 `python tools/make_figs_5_8.py --plot`。这两个命令会在对应章节内重写 SVG。

## 语料和切分

- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) 原文件 SHA-256 为 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。按原始字节顺序取前九成训练，余下验证。可能在行中间切断。
- [OpenWebText 10k](https://huggingface.co/datasets/stas/openwebtext-10k/blob/main/README.md) 使用[公开加载脚本](https://huggingface.co/datasets/stas/openwebtext-10k/blob/main/openwebtext-10k.py)中的存档地址。压缩包 SHA-256 为 `1dd150ffa3361ab32fa9f129d1b5ce20ac48728be16be436558f844d1761c572`。只读普通文本，按包内顺序取每份的前 2,048 字节，去除首尾 ASCII 空白，丢弃空片段与完全重复片段，前 640 份训练，随后 80 份验证。各自用两个换行拼接，允许窗口跨文件。没有排除近似转载、重复页眉或域名重合。原始网页语料可能含有冒犯性文本，实验记录仅保留摘要和模型生成的字节。
- 两份语料分别从种子 58 初始化相同模型。每 100 步及起点、第一步用验证流前 16,385 个字节算 16,384 个目标，窗口之间不传缓存。第一个窗口用位置 0 到 127 预测位置 1 到 128，第二个窗口用 128 到 255 预测 129 到 256，依此类推。不是全量验证，也没有独立测试集。每次呈现相同固定验证段。
- `play.json`、`web.json` 分别记录两次 1,200 步实验和温度 0.8、采样种子 0 的 96 字节续写。`extended.json` 从剧本第 1,200 步参数继续，重置优化器和调度，种子 59，峰值 0.001，预热 100 步，另训 12,000 步。计时包括取样到优化器更新，排除验证和存盘。意外中断后给原训练命令追加 `--resume`，吞吐只统计本次进程继续训练的部分。仅加载自己生成的断点。若已有完整 1,200 步记录，后续实验可直接复用。
- [attention.json](../5-7/attention.json) 固定从剧本 1,200 步模型分组，三份各自同预算继续训练。每次回放使用相同的 96 格预填充结果，经 16 步后缓存增长到 112 格。24 轮中位时长只代表该实现当次表现。
- `audit.json` 包含单批过拟合、断点续跑、未来扰动、缓存、逐层误差、宽度与结构对照，以及用程序生成的 24 张训练单和 8 张留出单的实验结果。参考实现直接按配置实例化并复制本地权重，无需下载预训练模型。不同设备、数学库或框架版本可能导致浮点值和采样文本变化。
