# 13.3 店规、自评与改写对照

2026 年 12 月 19 日，使用 [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`，SHA-256 为 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。推理服务采用 [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)，版本标识 7b923e60a，Apple 芯片，CPU 两线程，单槽，未启用 GPU 卸载。实验脚本为 [tools/eval_book_13_3.py](../../../tools/eval_book_13_3.py)。

在仓库根目录运行下列命令即可核对汇总，无需下载模型。使用 Python 3.12 标准库。

```bash
python3.12 tools/eval_book_13_3.py
```

如需独立推理，在模型所在目录启动本地服务。先把对应版本的 `llama-server` 加入命令搜索路径，保持进程运行。

```bash
llama-server --offline --host 127.0.0.1 --port 18533 --no-ui --no-agent \
  -m qwen2.5-0.5b-instruct-q4_k_m.gguf -a book-helper \
  --device none -ngl 0 --no-op-offload -t 2 -c 2048 -np 1 \
  --no-cache-prompt --cache-ram 0
```

另开终端回到仓库根目录，把结果写入一个新文件。

```bash
python3.12 tools/eval_book_13_3.py --run replay.json
python3.12 tools/eval_book_13_3.py --report replay.json
```

每组初版和再版数量各写四种登记记录，共 24 题。每题发出四个独立请求，温度 0，种子 133，每次最多生成 12 个词元。两条改写路线共享草稿和店规，只有一条再看到自评结果。这里只比较推理时的提示，未做参数训练。账单按各路线单独运行计算，共享的草稿各算一遍。

核对时先重建每一轮输入，再按停止原因与去掉首尾空白的答卷精确判分。草稿、直接改写、自评后改写分别正确 5、14、8 题。自评全部输出“合规。”，严格判分下无有效标签。额外允许去掉末尾一个句号时，答对 5 题，漏掉全部 19 份错误草稿。两次本机回放的 JSON 完全一致。输出可随软件、设备变化，四种登记方式共用一组数字，也不能把 24 题看成独立抽样。
