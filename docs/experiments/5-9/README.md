# 5.9 的可见范围与 5.10 的缓存复算

在仓库根目录准备独立 Python 环境，实跑使用 macOS、Apple M6、CPython 3.12.16、CPU 单线程。下载的是固定版本配置 JSON，两个脚本都不加载外部权重或执行模型仓库的代码。需要系统有 curl。

```bash
d=$(mktemp -d)
python3.12 -m venv "$d/venv"
py="$d/venv/bin/python"
"$py" -m pip install numpy==2.5.5 torch==2.16.0 transformers==5.23.0
"$py" tools/make_figs_5_9.py --output "$d/test"
"$py" tools/make_figs_5_10.py --output "$d/test"
```

结果写入临时目录下的 `docs/experiments` 和 `content/book`。脚本的 `CONFIGS` 列出来源、修订与文件摘要。若已保存 JSON，可加 `--config-dir` 指向该目录，文件名取各键名加 `.json`。只重画图时省略输出目录并加 `--plot`，从仓库中保存的记录读取，覆盖本章对应 SVG。

## 5.9 怎样复查变化量

[实测记录](visibility.json) 的 changes 按位置存放隐藏维上的最大绝对差。BERT、GPT-2 与 T5 是依次创建的独立微型随机实例，初始化前统一设种子 59，均使用普通注意力实现和评估模式。前三组只改输入最后一格，第四组只改 T5 解码器输入的最后一格。不能横比不同模型的数值大小来判断任务表现。

configs 中 bert、gpt2、qwen 依次是层数、宽、查询头、键值头、词表、位置字段。t5 按编码层、解码层、宽、头数、头宽、词表、位置字段记录。deepseek 用层数、宽、查询头、压缩宽、旋转维度、词表、位置字段。Llama 3 的 8B 尺寸来自[论文表 3](https://arxiv.org/html/2407.21783v3)与[首发模型卡](https://huggingface.co/meta-llama/Meta-Llama-3-8B)，未取受限配置。

## 5.10 怎样复查预算

[完整记录](../5-10/cache.json) 中 budgets 的单位是字节。按单请求、主干、无分片复制的净载荷估算，长度为 131,072 与 1,048,576。within_config 只判断是否超过发布配置的位置字段。false 对应纸面外推，true 也不保证任务效果。排除权重、暂存、压缩器尾部状态、量化元数据、辅助预测、并发和分页开销。

- DeepSeek-V4-Flash 仅取前 43 层。每个 512 维共享主记录的 64 个旋转分量用 BF16，其他用 FP8。每个 128 维索引键用 FP4。按净载荷计算，详见[技术报告](https://arxiv.org/pdf/2606.19348)的压缩结构、缓存和低精度章节。
- Qwen3.8-2.4T-A95B 的 23 层全局 KV 用 BF16，69 层循环按值头存 FP32 状态和三格 BF16 卷积历史。这是可替换的精度假设。实际引擎可能为短卷积额外分配空间。
- Gemma 4 31B 的全局注意力可以共享投影，但键和值经过不同处理，仍分别存储。按文本主干、窗口能够回收、键值均用 BF16 估算。
- routes 另用四层单头模型，统计一步解码读到的历史字节。每格完整 KV 256 字节，稀疏索引 8 字节，精读 256 条，窗口 512 格，递推状态每层 64 × 64 个 FP32 数。这三条线没有测硬件时间。
- toy 中 errors 对照每四步一次的分块递推与逐步更新。decay 比较重复 4,096 次保留 0.9999 时的数值误差，保存系数和更新后的状态都用对应精度。
