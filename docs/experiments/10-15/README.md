# 在模拟书店重新计算候选集

从仓库根目录运行。只想重算结果表时只需 Python 3.12 标准库。以下两行默认读随书 JSON，不下载模型，不调用外部服务。

```bash
python3.12 tools/calibrate_book_10_15.py
python3.12 tools/groups_book_10_15.py
```

## 从文本重新跑

课堂记录来自 macOS CPU。需要先安装依赖，下载模型后即可断网。下列操作在新目录写入虚拟环境、模型与两份复跑记录。模型文件沿用 10.3 的固定版本和 SHA-256 校验，来自 [Xenova 的 BGE 中文小模型](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)。

```bash
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install numpy==2.3.5 onnxruntime==1.32.0 tokenizers==0.22.2
PYTHONPATH=tools "$PY" -B - "$D/bge" <<'PYCODE'
from pathlib import Path
from eval_book_10_3 import prepare_model
import sys
prepare_model(Path(sys.argv[1]))
PYCODE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" -B tools/calibrate_book_10_15.py --model "$D/bge" --out "$D/calibration.json"
"$PY" -B tools/groups_book_10_15.py --model "$D/bge" --out "$D/grouped.json"
cmp "$D/calibration.json" docs/experiments/10-15/calibration.json
cmp "$D/grouped.json" docs/experiments/10-15/grouped.json
```

两次执行都从 10.3 的语料函数重新生成一万份公告。先滤掉公园店及旧版，再按生成顺序给 4,500 段从 0 开始编号。不要直接使用 10.3 全库向量文件，那一版的候选集合、编码批次和编号都不同。标题与正文用一个空格拼接，每批 32 段。问题不加前缀，每批一问。模型第一项隐藏向量归一化后做全库点积，乘一百万再按最近整数取整，恰好在中间时选偶数。相等的分数沿用入库顺序。异构 CPU、运行库与量化算子可能产生细小差异，若二进制文件有差异，先对同题比较分数和名次，再看临界处的集合变化。两份记录都不含机器时间。

## 怎样读每一条

- `q` 为问题，`gold` 是标准段编号，`first` 按名次记录前三段编号。用 `tools/calibrate_book_10_15.py` 的 `public()[编号]` 取回原公告段号和文字。
- `rank` 从 1 开始。无可见答案题的 `gold`、`rank` 和 `target` 为空。
- `best` 为最高分，`second` 为第一名领先第二名的分数，`target` 为第一名领先标准段的分数。
- 第一份记录的 `sizes` 与文件顶层的 `thresholds` 逐项对应。第二份中只有两项，分别对应统一上限和题目书类的上限。给定上限时，检查 `rank <= size` 即可复算命中。记录保存了复核表格所需的摘要，改变上限后需要重新打分才能得到新的集合长度。

## 什么没有测

第一轮有 499 道书面校准题、500 道成对改写题、499 道口语校准题和 50 道无公开答案的对照题，共 2,048 行。第二轮从剩余 752 个组合取 375 个校准、377 个比较。组合不重叠，区域、店名、别名和公告仍复用。它们无法代表真实客户和新门店。所有查询均在公开库上进行，权限判断是模拟设定。只检验候选证据，不调用生成模型，也未统计人工处理时长。

如要根据随书第二份记录重新绘图，运行 `python3.12 tools/make_figs_10_15.py`。这条命令会重写 `content/book/10-15/figs/groups.svg`。
