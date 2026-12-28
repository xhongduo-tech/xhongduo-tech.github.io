# 2.1 词频命令与单机计数实验

从本目录开始，使用 Python 3.12。输入按空白切分，保留标点，调用 `casefold` 合并大小写，次数并列时先出现的词优先。中文连续文字不会自动分词。命令将 JSON 结果写到标准输出，`--log` 另把摘要写到标准错误。显式 `-k` 优先，其次环境变量 `BOOK_K`，默认取三项。数量须为正整数。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
book-count orders.txt -k 2
python -m pytest -q
python -m mypy src tests
ruff check src tests measure.py measure_cards.py
ruff format --check src tests measure.py measure_cards.py
python -m build --wheel
python3.12 -m venv .verify
.verify/bin/python -m pip install --no-index dist/book_count_lab-0.1.0-py3-none-any.whl
.verify/bin/book-count orders.txt -k 2
```

2026 年 12 月 19 日在两个新建环境验证。可编辑安装与独立 wheel 安装都输出 `[["再版", 3], ["初版", 2]]`，13 项测试通过。实测采用 CPython 3.12.16、pytest 9.2.0、mypy 2.5.0、Ruff 0.17.8 和 build 1.6.1。打包不包含样例文件，安装后仍需提供输入路径。没有发布到包索引。

2026 年 12 月 20 日新增两项配置检查。BOOK_K 设成 two 时，省略名额会报错，显式传入 -k 2 则可成功。15 项测试、类型检查、代码与格式检查全部通过。重新构建 wheel 并在独立环境核对了输出。

2026 年 12 月 28 日补测 Python 调用边界。直接调用 `top_words` 时会拒绝布尔名额和单个字符串，单行文本请写成 `top_words([text])`。默认取三名，迭代器读完后再用将得到空列表。沿用上述工具版本，18 项测试、类型、代码和格式检查均通过。另在独立环境安装本地 wheel，离开源码目录重跑样例，得到相同的前两名。

另一个程序 `measure.py` 只用标准库。它对每组数据先检查两个完整结果相等，再计时五次，最后单独测一次内存。`measurements.json` 是本机 ARM64 macOS 的原始记录。输入已驻留在内存，测量不含分词和读盘。`tracemalloc` 统计这段时间内被跟踪的分配峰值。不同机器的耗时会变化。

```bash
python measure.py
python -m cProfile -s cumulative measure.py
```

在[下一章](../2-2/)可看到相同的计算怎样影响 Linux 的进程监控。

## 2.1.2 一百万张卡片

在仓库根目录运行 `python3.12 docs/experiments/2-1/measure_cards.py`。对照 [cards.json](cards.json) 中两次正反顺序的测量。每轮在列表仍持有所有卡片时记录 tracemalloc 的当前值，统一复用书名和整数。分配器、解释器版本以及预热状态会影响读数，比较时请同时报告环境和运行顺序。
