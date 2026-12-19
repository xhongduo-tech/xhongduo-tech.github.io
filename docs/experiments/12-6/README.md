# 12.6 两种提示下的本地任务回放

2026 年 12 月 19 日，使用 [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`，SHA-256 为 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。推理服务采用 [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)，版本标识 7b923e60a，Apple 芯片，CPU 两线程，单槽，未启用 GPU 卸载。实验脚本为 [tools/eval_book_12_6.py](../../../tools/eval_book_12_6.py)。

在仓库根目录运行下列命令即可核对汇总，无需下载模型。使用 Python 3.12 标准库。

```bash
python3.12 tools/eval_book_12_6.py --report --out docs/experiments/12-6/traces.jsonl
```

如需独立推理，在模型所在目录启动本地服务。先把对应版本的 `llama-server` 加入命令搜索路径，保持进程运行。

```bash
llama-server --offline --host 127.0.0.1 --port 18428 --no-ui --no-agent \
  -m qwen2.5-0.5b-instruct-q4_k_m.gguf -a book-helper \
  --device none -ngl 0 --no-op-offload -t 2 -c 2048 -np 1 \
  --no-cache-prompt --cache-ram 0
```

再在仓库根目录的另一个终端中运行。输出文件需使用新文件名，避免覆盖记录。文件题用到系统的 `head`、`tail`、`wc` 和 `cat`，只在新建的临时目录读取合成数据。模型只能选择固定标签，不能传入指令或路径。

```bash
python3.12 tools/eval_book_12_6.py --out replay.jsonl
```

两种提示共享模型、数据、题序和采样设置。每次调用最多生成 12 个词元，温度 0.6，top-k 为 40，top-p 为 0.9。三轮起始种子为 17、41、83。文件题第一步选择工具，第二步用起始种子加一作答。库存题只执行作答步骤。每行记录请求、输出、种子、停止原因、输入与生成词元合计、参考答案和判定。总步骤按模型调用计。采样结果可能随运行环境变化，词元总数仅作资源用量，不换算成现金费用。

| 任务 | 提示 | 三轮各自命中 | 三轮总词元 | 至少成功一次的题数 | 三次全对的题数 |
| --- | --- | --- | ---: | ---: | ---: |
| 文件，8 题 | 基础 | 3、3、2 | 3,390 | 4 | 2 |
| 文件，8 题 | 带提示 | 4、3、4 | 4,318 | 4 | 3 |
| 书店，20 题 | 基础 | 8、9、9 | 4,527 | 14 | 5 |
| 书店，20 题 | 带提示 | 14、13、14 | 5,904 | 16 | 11 |

文件题只覆盖受限命令选择与读取结果，不可作为 Terminal-Bench 的官方成绩。书店题由四组数字各生成五种记录，题目之间有关联。首次运行前由作者自建，公开后应作为回归练习另留新题验收。全部 168 条记录均保留，包括错误回答。
