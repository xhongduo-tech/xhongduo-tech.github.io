# 书店填参与 BFCL V4 数值参数子集

在 CPU 上冻结 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) 的主干与输入嵌入，复制输出表中带前置空格的 A 到 H 八行。使用自编英文书店指令对这 4,608 个数做监督微调。程序按给定的函数名和必填参数组装调用对象，不执行调用。使用了 [BFCL V4](https://gorilla.cs.berkeley.edu/leaderboard) 的 [Simple Python 数据和候选答案](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data)。仓库只保存代码、摘要、分项计数和命中题号。

## 复跑

在仓库根目录用 Python 3.12 运行。下列命令把下载文件和新结果留在临时目录。已有对应修订的本地权重时可直接指定模型目录。脚本会核对权重、分词器和两份题集的摘要。

```sh
D=$(mktemp -d)
mkdir -p "$D/model" "$D/data/possible_answer"
python3.12 -m venv "$D/venv"
PY="$D/venv/bin/python"
"$PY" -m pip install torch==2.16.0 transformers==5.27.1
model=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac
for file in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
    curl -fLsS "$model/$file" -o "$D/model/$file"
done
data=https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data
for file in BFCL_v4_simple_python.json possible_answer/BFCL_v4_simple_python.json
do
    curl -fLsS "$data/$file" -o "$D/data/$file"
done
TOKENIZERS_PARALLELISM=false "$PY" tools/calls_book_8_9.py "$D/model" "$D/data" "$D/calls.json"
```

## 读结果

- `ordered` 与 `shuffled` 的训练题是同一批 144 个函数调用，每个有 2、3 或 4 个必填参数，各 48 个。前者按参数声明顺序写请求，后者随机打乱请求中各项的顺序。打乱后允许偶然保持不变。每份教材共 432 个四选一以内的单项问题。两组分别从同一个输出表开始，训练 10 轮，每批 24 项，学习率 0.001，AdamW 无权重衰减。
- `initial` 是未微调的同一组输出行。`position` 按顺序填数字，数字不足时重复末项。后者不需要语言模型。
- `easy` 与 `challenge` 复用另一批 60 次调用，各 180 项。前者按声明顺序陈述，后者打乱，场景、函数名、字段和话术都与训练不同。`reversed` 与 `challenge` 的请求相同，只反转待选数字顺序并重编字母。没有用这些成绩选择训练轮次。
- `bfcl` 筛出 400 道 Simple Python 中必填字段非空且全部为整数或浮点数的 99 道。候选只取用户原文中十进制数字片段，含可选正负号和小数部分。不会解析拼写数字、百分比语义、千位分隔或表达式。每个参数独立选择，可重复。没有候选、超过八项或不能把非整数赋给整数字段时放弃整次提交。这批无超过八个候选的题。
- 本地判分逐项对照官方候选值。可选参数一律省略，只有候选答案含空字符串才接受该省略。只有所有字段同时通过才计一次调用正确。每项另算一次局部命中，即使同一题其他字段失败仍计入单项统计。`optional_block` 记录已提交却缺必要可选值的题数，这些题也可能有别的错误。`decisions` 与 `bfcl_ids` 逐题对齐。
- 模型仅选数字，函数名与字段由程序提供。没有检查模型能否自己输出合法语法、是否应该调用、如何选择工具、多轮恢复或最终状态。此处没有运行官方全套判分器，不可与 BFCL 总榜比较。语言模型预训练时是否接触过公开问题未知。
