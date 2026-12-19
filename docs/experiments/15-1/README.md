# 15.1 和 15.2 共用的日程助手实验

九条固定格式的英文通知、八个公开活动，E7 在第二版由周六改到周日。所有请求、通知和故障均为虚构。真实运行了 SQLite 检索、本地模型、字段核对和 OpenTelemetry 内存追踪。没有远程供应商、实际用户、灰度投放或外部账单。

## 从空目录开始

在仓库根目录执行下列命令。若已按 [14.1](../14-1/README.md) 下载了[同一版模型](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)，可设置 MODEL_DIR 指向该目录，跳过下载。程序只从本地读 safetensors，并先核对模型文件的 SHA-256。

```sh
d=$(mktemp -d)
python3.12 -m venv "$d/venv"
. "$d/venv/bin/activate"
python -m pip install torch==2.16.0 transformers==5.23.0 safetensors==0.8.0 \
    huggingface_hub==2.8.0 opentelemetry-sdk==1.46.2
MODEL_DIR="$d/model"
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
    config.json generation_config.json tokenizer_config.json tokenizer.json \
    special_tokens_map.json vocab.json model.safetensors \
    --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$MODEL_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python tools/ops_book_15.py "$MODEL_DIR" --gate latest
python tools/ops_book_15.py "$MODEL_DIR" "$d/out"
python tools/make_figs_15_1.py --source "$d/out" --output "$d/fig"
```

新版本的验收命令应输出 `0 []`，退出码为 0。单独执行下面的反例，预期打印唯一错题 E7 第二版并以 1 退出。若错误来自文件或环境，不能算作成功复现。

```sh
python tools/ops_book_15.py "$MODEL_DIR" --gate legacy
```

[实验程序](../../../tools/ops_book_15.py)会在输出目录内新建 release.json 与 cost.json，不覆盖同名文件。[制图程序](../../../tools/make_figs_15_1.py)将两张图放在临时目录下对应的 content/book 路径。若只想从随书记录复作原图，执行 `python tools/make_figs_15_1.py --output "$d/fig0"`，只需 Python 3.12 标准库。

## 核对方法

- [release.json](release.json) 的 tests 独立给出十二道题的预期答案、实际答案与取回的版本。faults 把推理分支改为不可用，E1 读取可信字段，E7 转人工。reviews 用种子 152 从首轮 full 中均匀抽十条。targeted 单独重查 E7 两版及 A17，供定向核查。这三条不进入一百次回放的统计。
- [cost.json](../15-2/cost.json) 的 workload 每行按顺序给出活动、快照与期望结果。种子 151 打乱每组十个问题。trials 为三个轮次各五条，按 full、short、memo、route、rules 循环移位 0、2、4 位。每条内的 us 顺序与 workload 完全对应。各轮复用同一批题。
- 模型按聊天模板读取通知和问题，在答句开头后只选一个词。比较四个候选的原始分数，不采样。unconstrained_in_set 只数全词表最高分落在四个候选中的次数。outputs 等于实际推理次数，correct 同时计入恰当的报缺与权限拒绝。所有方案都用严格模板比对，rules 还直接从模板提取星期。程序断言每个方案每轮都答对 100 条，没有测试自由生成。
- 费用 microcredits 是输入格数乘 2 加输出格数乘 8，单价虚构。每轮完整通知、缩短、再缓存、再路由、纯规则的用量费用依次为 20,320、10,240、1,152、640、0。没有对 CPU、存储和维护工作定价。

## 如何复算计时

Apple M6，macOS 27.2.1，Python 3.12.16，SQLite 3.55.0，CPU 单计算线程，FP32 与 SDPA。每个方案用 E1 和 E7 预热，正式记录前清空结果缓存。处理时逐条串行，用 perf_counter_ns 包住调用及追踪写入内存，四舍五入到微秒。计时排除进程启动、数据库建立、模型加载、预热、结果统计和磁盘写入。父 span 在追踪器内部计时，未包含自身结束后的导出开销。

每轮先把一百个耗时从小到大排序，取第 50、95、99 项。表格对三个轮次的同一指标取中位数，再换算为毫秒。图中保留首轮 route 的读数。不同进程与设备的耗时会变化，先对齐题目、结果和用量，再比较自己的分布。

```sh
python - "$d/out/cost.json" <<'PY'
from pathlib import Path
import json, math, statistics, sys
runs = json.loads(Path(sys.argv[1]).read_text())["trials"]
for name in ("full", "short", "memo", "route", "rules"):
    rows = [r for r in runs if r["plan"] == name]
    assert len(rows) == 3
    values = []
    for row in rows:
        times, s = sorted(row["us"]), row["stats"]
        assert len(times) == 100 == s["correct"]
        assert s["microcredits"] == 2*s["inputs"] + 8*s["outputs"]
        qs = [times[math.ceil(q*len(times)/100)-1] for q in [50,95,99]]
        assert qs == [s["p50_us"], s["p95_us"], s["p99_us"]]
        values.append([statistics.mean(times), *qs])
    print(name, [round(statistics.median(col)/1000, 3) for col in zip(*values)])
PY
```
