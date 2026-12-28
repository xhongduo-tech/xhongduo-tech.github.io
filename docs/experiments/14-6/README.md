# 14.6 用 Lean 核验十道引理

先重放 [模型选择记录](proofs.json)，再按需要重新生成。第一种只需 Lean 4.37.1 和 Python 3.12，无需下载模型或访问网络。脚本不依赖 Mathlib。请从仓库根目录执行，输出写入新文件。

```sh
d=$(mktemp -d)
python3.12 tools/prove_book_14_6.py "$(command -v lean)" "$d/replay.json" --replay docs/experiments/14-6/proofs.json
```

[程序](../../../tools/prove_book_14_6.py)锁定十道 Lean 命题和十个策略。每次把一个选项对应的预设文本填入证明位置。模型只能返回单个字母，无法改题、增加假设、提交任意代码或调用工具。每次运行 Lean 最多 20 秒，非零退出、出现错误、缺少公理报告或依赖 sorryAx 都不接收。允许标准逻辑公理，保留警告和 `#print axioms` 结果。第十题有未使用变量警告。另有两道常数命题检查拒绝和通过路径，不计入成绩。

## 在本机重新选策略

使用 [Qwen2.5-Coder-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f) 的 qwen2.5-coder-0.5b-instruct-q4_k_m.gguf，文件 491400064 字节，SHA-256 为 `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32`。实测为 llama.cpp b13368，Apple 芯片 CPU。将 MODEL 设为本地模型文件，运行下列服务。第二个终端使用新建的目录保存结果。用完结束该服务。

```sh
llama-server --offline --host 127.0.0.1 --port 18429 --no-ui --no-agent \
  -m "$MODEL" -a book-helper --device none -ngl 0 --no-op-offload \
  -t 4 -c 2048 -np 1 --no-cache-prompt --cache-ram 0
```

```sh
d=$(mktemp -d)
python3.12 tools/prove_book_14_6.py "$(command -v lean)" "$d/fresh.json"
```

## 数字怎样读

- model 每题最多选三次。温度 0、种子 17，去掉已失败选项后重新给出剩余清单，不输入错误消息。每轮只生成一个受限字母。实测两次相同。
- fixed 是预设的 A、B、C。遇到成功即停。posthoc 是看到数据后增加的 B、D、C，专门检验能否用一份固定清单复现策略顺序。它使用本次观测信息，不能充当预先独立的基准。
- repair 仅在模型三次失败后按字母顺序另找可过的策略。额外通过的三题不计入模型成绩。checks 存每个实际用过的选项和诊断。同一命题同一选项仅请求 Lean 一次，后续对照复用结果。
- 这十道基础题由作者选定，策略清单包含针对题型的直接证明。这里只测单步策略选择。命题已用 Lean 写好，输入没有自然语言题面，无法评价翻译、长证明搜索或竞赛解题能力。

## 封顶规则的充要条件

在仓库根目录运行 `lean docs/experiments/14-6/Cap.lean`。[独立证明](Cap.lean)使用 Lean 4.37.1，无需导入 Mathlib。输出列出 propext、Classical.choice、Quot.sound，并在上限 32 时算得 (31, 32)。变量范围是任意自然数，不额外限制小计必须能从货架上的单价和数量相乘得到。

同一文件中 `shelfGain` 则把两个原始小计限制在十种允许值内。旧分不足 32 时，单独增加一分练习小计能拿足两分。运行时会多打印这条引理依赖的公理。它没有证明新小计也是允许值，更没有规定如何从旧卡改出新卡。
