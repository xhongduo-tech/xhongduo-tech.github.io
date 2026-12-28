# 11.8 · 让四格书架上的夹爪取书

本章实际在 CPU 上加载了固定的视觉语言模型，提取表示，训练动作头并在离散环境中逐步打分。全部场景由脚本生成。没有连接设备，没有使用 LIBERO 或其他机器人基准的数据。整个实验只允许向左、向右和取书三种操作。

## 只重放

从仓库根目录运行。Python 3.12 标准库足够，无需联网。训练脚本不带参数时读取留档的动作表，重放脚本逐项核对配对记录。

```sh
python3.12 -B tools/train_book_11_8.py
python3.12 -B tools/replay_book_11_8.py
```

`actions.json` 记录输入编号、每 20 步的验证结果和选中轮次的动作表。`actions[i][p]` 对应第 i 条图文输入从位置 p 出发时的首个决定，两项都从零数。动作头确定性取最高分，重新查表就能还原每一次出发的轨迹。下面重放四条不同结局。

```sh
PYTHONPATH=tools python3.12 -B - <<'PY'
from train_book_11_8 import ROOT, cases, trial
import json
run = json.loads((ROOT / "actions.json").read_text())["runs"][0]
for i, p in [(128, 0), (139, 0), (132, 0), (140, 1)]:
    theme, red, blue, color, split = cases()[i]
    commands = run["actions"][i]
    print(i, p, commands, trial(commands, (red, blue)[color], p))
PY
```

`paired.json` 中 `both_colors` 的键是同一张图、同一起点、同一训练种子下红蓝两条指令共成功了几次，值是对应的配对数。`goal_by_distance` 统计成功路线的初始距离。只在成功且原本需要移动的路线上模拟第一次移动失效，`open_loop` 仍按原位置计划执行，`feedback` 每次根据实际位置重新查表。

把首次移动失效延长到前两次或三次，参加重放的路线与五步限额不变。只改变开头连续无位移的次数，不写入原记录。查看 `new feedback`，169 条新摆法路线里分别有 133 条和 76 条成功。

```sh
python3.12 -B tools/replay_book_11_8.py --misses 2
python3.12 -B tools/replay_book_11_8.py --misses 3
```

## 重新提取图文表示并训练

本机使用 Python 3.12.16、NumPy 2.5.5、PyTorch 2.16.0、Transformers 5.23.0。模型来自 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)，权重约 513 MB，由脚本校验 SHA-256。保留原作者的模型许可与使用条件。使用 Transformers 内置的 Idefics3 类和自定义的固定输入模板，直接读取 tokenizer.json，未启用远程代码。

```sh
unset PYTHONPATH
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install torch==2.16.0 transformers==5.23.0 numpy==2.5.5
mkdir "$D/model"
base=https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
for name in config.json generation_config.json tokenizer.json model.safetensors
do
    curl -fsSL "$base/$name" -o "$D/model/$name"
done
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
"$PY" -B tools/train_book_11_8.py --model "$D/model" \
  --features "$D/book.npz" --out "$D/actions.json"
"$PY" -B tools/replay_book_11_8.py --read "$D/actions.json" --out "$D/paired.json"
cmp "$D/actions.json" docs/experiments/11-8/actions.json
cmp "$D/paired.json" docs/experiments/11-8/paired.json
```

若已有图文表示，可省掉 `--model`，给已有的 `--features` 文件和一个新的 `--out`。脚本不会覆盖已有实验记录。CPU 实现或依赖版本不同，浮点结果及选中轮次可能变化。先查首条图文输入复用视觉特征与直接前向的差异，再核对训练曲线、选择轮次和每组实测分子分母。`python3.12 -B tools/make_figs_11_8.py` 从留档第 140 号输入生成正文插图，会覆盖同名 SVG。

## 拆分与解释

12 种外观按序号划分。0 到 5 训练，6 到 7 选轮次，8 到 11 测试。熟悉位置对为 01、12、23、03，新位置对为 02、13，仅在测试外观中出现。每对有两种颜色排列，每张图有两条颜色指令，每条有四个出发点。种子 118、119、120 只改变动作头的初始参数，共用完全相同的场景。三个种子分别选验证集成功次数最高的最早一轮。测试用的动作从同次前向结果取出，不按测试成绩选轮次。

干预时评分目标不动。相邻两行是同图换指令，每四行中前两行和后两行互为换色。切换最低位得到改指令的行号，切换次低位得到改图片颜色的行号。两位都换等价于改组任务，同时保留实际目标位置。只换指令或只换颜色时的总分相同是配对构造导致，不能当成两项独立证据。
