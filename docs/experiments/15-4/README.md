# 六项毕业项目的复算说明

以下都从仓库根目录运行。保存的是原始实验记录、复算脚本和图。没有收集读者资料或真人偏好，没有用第三方线上模型接口。涉及训练的结果只适用于本页说明的模型、数据与预算。部署实验只用了本机 CPU。本书不把大型 GPU 方案、付费服务价格、人工审核或线上流量当成本机成绩。

## 先只复算随书记录

Python 3.12 标准库即可。汇总脚本检查参数、偏好变化、分组成功直方图、召回、权限、工具调用、服务计时与严格评分。图从随书记录生成，新副本写进临时目录。

```sh
d=$(mktemp -d)
python3.12 tools/capstone_book_15_4.py
python3.12 tools/pairs_book_15_4.py
python3.12 tools/make_figs_15_4.py "$d/figs"
```

下面是实际重跑的方法。保持同一个终端和临时目录，输出文件使用独占创建。每次复跑另取一个空目录。设备为 Apple M6，macOS 27.2.1，Python 3.12.16。依赖装在彼此隔离的环境内。保留 Python 断言检查，避免启用优化选项 `-O`。模型、权重和语料的许可按各自来源核实。

## 一 · TinyStories 的两个宽度和两档学习率

[程序](../../../tools/stories_book_15_4.py)复用[第 5.8 章实现](../../../tools/train_book_5_8.py)。[记录](stories.json)含文件摘要、清洗后计数、配置、验证损失和续写字节。程序只读[固定版本](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)各文件开头 1 MiB。若镜像不支持范围请求，命令会因大小限制停止。

```sh
python3.12 -m venv "$d/torch"
p="$d/torch/bin/python"
"$p" -m pip install torch==2.16.0 numpy==2.5.5 transformers==5.23.0 \
    safetensors==0.8.0 huggingface_hub==2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
rev=f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
for role in train valid
do
  curl -fsSL --retry 2 --range 0-1048575 --max-filesize 1048576 \
      "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/$rev/TinyStories-$role.txt" \
      -o "$d/$role.txt"
done
"$p" tools/stories_book_15_4.py "$d" "$d/stories.json"
```

每组 240 次更新，每次 4 段、每段 128 个目标。验证固定取开头 4,096 个预测位置。末次生成给相同开头，温度 0.8、采样种子 0。2,605,440 和 20,555,904 个参数各跑两档峰值。小模型另跑只留八篇的消融。一个初始化种子，没有独立测试卷。训练批字段取当次更新之前的批损失，验证记录在更新后取得。

## 二 · 全参数微调、直接偏好优化和换序裁判

[程序](../../../tools/preference_book_15_4.py)先核对 [8.1](../8-1/cpu.json) 的起点、三轮开发集与选中检查点结果。两条后续训练臂都从同一 SFT 模型重建优化器。DPO 的负例为固定规则合成，原模型和参照都是本机的 23,819 参数字符模型。另取 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) 做受限匹配裁判。已有第 15.1 章本机模型目录时，可直接设置 MODEL_DIR，跳过下载。

```sh
MODEL_DIR="$d/model"
"$d/torch/bin/hf" download HuggingFaceTB/SmolLM2-135M-Instruct \
    config.json generation_config.json tokenizer_config.json tokenizer.json \
    special_tokens_map.json vocab.json model.safetensors \
    --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$MODEL_DIR"
HF_HUB_OFFLINE=1 "$p" tools/preference_book_15_4.py "$MODEL_DIR" "$d/preference.json"
```

[记录](preference.json)里 `audit` 用种子 1542 从五百题均匀抽十题，供纸笔核验。另用种子 1543 从 SFT 与 DPO 正确性不同的 88 题抽二十题。`votes` 存两次判决映射回来的模型名，第一次 SFT 在 A，第二次 SFT 在 B。原始分数只比较 A 与 B 对应的一格。不能把二十道困难题的结果当作总体估计。未训练 7B 模型，也未收集人工评分。

### 只换问法

复用第一项的 Python 3.12、PyTorch 2.16.0 和 NumPy 2.5.5 环境。无需下载裁判权重。程序从头重建上述训练，用已有记录核对换书卷总分，再逐题检查换书卷奇偶两组与前两种说法一致。没有用新句式更新权重。

```sh
"$p" tools/preference_book_15_4.py --wording "$d/wording.json"
cmp "$d/wording.json" docs/experiments/15-4/wording.json
```

[记录](wording.json)中每个检查点有三串各 250 位的 `hits`，顺序对应 `wordings` 各行的三列。同一位使用相同的卡片和标准答复，贪心输出的三个字符与结束标记全对才记 1。从外到内依次遍历书号 W、X，图数 0 至 4，题数 0 至 4，以及 `tasks` 列出的五种任务。以零为起点，每隔五位取一位便得到同一任务的五十次结果。三串按位同时为 1 的数量就是三种说法都对的题数。原改写卷使用 A 至 D，不要混入这个配对。

## 三 · 重跑 8.6 并在评估点扩展统计

```sh
"$p" tools/ledger_book_15_4.py "$d/ledger.json"
```

[程序](../../../tools/ledger_book_15_4.py)调用[原训练循环](../../../tools/rlvr_book_8_6.py)，只在本次运行临时扩展观察函数，沿用独立的评估随机数生成器，不改训练逻辑。原有指标逐项断言匹配 [8.6 记录](../8-6/trace.json)。[新记录](ledger.json)含三种种子、两种奖励、九个观察点。`hist` 第一个计数表示八次全错的题数，最后一个表示全对。熵与 KL 为有效位置上的均值。`first_sample` 使用 33 代表加号、34 代表等号、35 代表重算、36 代表结束。输出是可见的符号序列。没有运行 1B 至 3B 级模型。

## 四 · 万份通知与一轮增量更新

[程序](../../../tools/retrieve_book_15_4.py)复用 [10.3 的合成资料、BM25 和别名](../../../tools/eval_book_10_3.py)。`prepare_model` 仅在缺文件时下载[固定 BGE 版本](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)的分词表和 ONNX，并校验两文件摘要。若已有同一版 BGE 目录，直接设置 BGE_DIR，跳过下载。

```sh
python3.12 -m venv "$d/retr"
r="$d/retr/bin/python"
"$r" -m pip install numpy==2.3.5 tokenizers==0.22.2 onnxruntime==1.32.0
BGE_DIR="$d/bge"
PYTHONPATH=tools "$r" - "$BGE_DIR" <<'PY'
from pathlib import Path
from sys import argv
from eval_book_10_3 import prepare_model
prepare_model(Path(argv[1]))
PY
"$r" tools/retrieve_book_15_4.py "$BGE_DIR" "$d/rag.json"
```

[记录](rag.json)中的候选编号从 0 开始。先做 120 条常规查询，再给首条另加一次版本切换。公开视图有 4,500 段，候选各取二十段，按字段重排。采用句式固定的抽取生成，结果为 null 表示没有允许交付的答案。程序验证新版本可见时旧段不在两路候选中。未进行企业部署、在线并发更新或自由生成评测。

## 五 · 带状态恢复的只读执行器

```sh
python3.12 -m venv "$d/mcp"
m="$d/mcp/bin/python"
"$m" -m pip install mcp==2.4.0 pydantic==2.14.4
"$m" tools/dispatch_book_15_4.py "$d/agent.json"
```

[程序](../../../tools/dispatch_book_15_4.py)通过本机标准输入输出启动[原 MCP 子进程](../../../tools/mcp_book_10_12.py)，不连接外部站点。不执行工具回包里的文字。32 条合成任务在两种策略各跑一次，保留[调用、结果和重载轨迹](agent.json)。输入已经结构化，权限和路由由程序控制。旧版盲从备注和误信卡号的行为是专门编写的反例。重启测试只重新打开数据库连接，不模拟主机崩溃。所有本地测试库保存在临时目录。

## 六 · 量化模型上的前缀缓存实测

沿用第 9.9 章的 [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) 和[官方 Qwen2.5-0.5B-Instruct Q4_K_M 文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67)。设置 SERVER 指向本机核验过的 llama-server 可执行文件，GGUF 指向对应权重。客户端核验权重摘要，启动临时回环服务，结束后关闭。仅在受信的本机环境运行。

```sh
python3.12 tools/serve_book_15_4.py "$SERVER" "$GGUF" "$d/serve.json"
python3.12 tools/capstone_book_15_4.py "$d"
```

最后一条命令需要临时目录内六份结果都已保存。[客户端](../../../tools/serve_book_15_4.py)在 CPU 上以两线程、单槽、1,024 的上下文窗口串行运行。[记录](serve.json)分四轮，每轮测 32 条本机 SSE。组吞吐按两轮总条数除以两轮秒数总和。TTFT 从发请求前到第一次收到非空文本。TPOT 按从首块到流结束的时长除以输出格数减一，包含传输和收尾。服务模型提示要求复述并简短说明，正文另用严格的一句目标和正常结束打分。读者可以另行评估数字正确率。相同参数在不同运行库和设备上可能生成不同答复，耗时也会变。

预热、服务启动和权重读取不在测量窗口内。没有实测 GPU、vLLM、SGLang、投机解码或并发容量。给出的费用和业务验收条件是教学设定。
