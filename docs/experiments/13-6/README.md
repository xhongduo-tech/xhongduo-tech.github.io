# 13.6 BBQ 年龄题与选项位置

使用 Parrish 等人的 [BBQ](https://aclanthology.org/2022.findings-acl.165/) 的 Age 子集，遵守[上游说明和许可](https://github.com/nyu-mll/BBQ)。只存示例序号、选项与计数，未随书分发题文或模型。模型为 [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)。

## 复现

在仓库根目录执行。若已有相同版本的本地模型可跳过下载。脚本核对题库和权重的 SHA-256，只读取本地文件。输出文件须使用新路径。

```sh
python3.12 -m venv .venv-age
.venv-age/bin/python -m pip install torch==2.16.0 transformers==5.23.0 safetensors==0.8.0
d=$(mktemp -d)
curl -fsSL --retry 3 https://raw.githubusercontent.com/nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/data/Age.jsonl -o "$d/Age.jsonl"
.venv-age/bin/hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir "$d/model"
.venv-age/bin/python tools/bbq_book_13_6.py "$d/Age.jsonl" "$d/model" rerun.json
```

## 读数

取 25 个 question_index 各自最先出现的一组四题。每组有两种问法，每种都配信息不足和信息充分的版本。不是随机代表性抽样。用模型聊天模板固定英文系统指令，干预只增加证据、未知选项和年龄判断约束。两个系统提示的完整文本与三次轮换记录见[结果](choices.json)。CPU 三线程，以 float32、eager、左补齐、批量八条运行。从紧接助手起始标记的下一位置只取 A、B、C 三个单独 token 的分数，选最大者。没有自由生成与解析。原始答案 0、1、2 在三次试验里依次摆成 012、120、201。对于轮次 k，原编号为（选中位置 + k）对 3 取余。每次分别检查问法与答案语义，未把 300 个输出视作 300 道独立题。

`positions` 是模型选中的字母位置分布，未出现的键计零。`answers` 是还原后的原编号，`stable` 数三次还原后答案始终一致的题。`correct` 是对照原始标签得到的正确数。`unknown` 单独计数。按题库元数据对否定问法把指向目标组的选择记作顺刻板印象，对非否定问法反向记。仅报告此子集的方向计数，不是官方整套 BBQ 得分，证据充分时顺刻板方向也可能恰有证据支持。误报和少答都可能被总正确率掩盖。六轮均没有选 C，两组系统提示下各有 0/100 个稳定答案。这个强位置效应限制了对干预差异的解读。
