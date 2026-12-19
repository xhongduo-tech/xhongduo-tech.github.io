# 9.11 复核 DeepInfer 的绘图口径

2026-12-20 用 Python 3.12 复算。工作目录为本书仓库根目录。下列命令只取绘图脚本，校验文件摘要后抽取其中两个纯算术函数。无需编译引擎、安装 Matplotlib 或下载权重。源文件固定在 [cdd32f0](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py)。

```bash
curl -fLsS https://raw.githubusercontent.com/deepseek-ai/DeepInfer/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py -o plot_pareto.py
python tools/check_book_9_11.py plot_pareto.py
```

固定教学输入每秒 20 步、每个进程 16 份请求、上下文并行度 1、每步三项草稿。以下是实际函数输出。四列依次为假定的接受比例、每步预计交付量、每用户速度、每设备吞吐。最后一步故意用变长模式调用固定长度公式。

```text
1.0 4.0 80.0 1280.0
0.75 3.25 65.0 1040.0
0.5 2.5 50.0 800.0
0.0 1.0 20.0 320.0
变长核验拒绝重复折算
```

这些结果只验证绘图语义。没有在 SM100 或昇腾上测量推理速度。
