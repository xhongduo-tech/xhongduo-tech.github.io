# 13.4 把送书者换成另一个人

这是 [IOI 论文](https://arxiv.org/abs/2211.00593)启发的局部激活修补实验。只检验最后一个位置的单头输出与指定三头的联合干预。原论文的完整电路、数据集、路径修补与完整性测试不在本次复现范围。

## 本机回放

2026 年 12 月 19 日在 Apple 芯片 CPU、Python 3.12.16、三条 PyTorch 线程上运行。为实验创建独立环境。从仓库根目录运行以下命令。在仓库根目录执行 `python3.12 tools/eval_book_13_4.py` 即可用标准库重排留档的 144 个头、核对两组逐句联合增量和非加性，再读出汇总。用 `--report 文件名` 可指定自己的记录。这一步不会重算模型。下列依赖仅用于重新做干预。

```sh
python3.12 -m venv .venv-ioi
.venv-ioi/bin/python -m pip install torch==2.16.0 transformers==5.23.0 transformer-lens==4.5.0
.venv-ioi/bin/hf download openai-community/gpt2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  config.json tokenizer_config.json tokenizer.json vocab.json merges.txt model.safetensors --local-dir gpt2-ioi
export HF_HUB_OFFLINE=1
.venv-ioi/bin/python tools/eval_book_13_4.py --model gpt2-ioi --out replay.json
.venv-ioi/bin/python tools/check_book_13_4.py --model gpt2-ioi --out crossed-replay.json
```

可把 [模型目录](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)中的六个文件直接放入指定路径。权重文件 SHA-256 为 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`。本次以 HTTP 逐文件取得，用脚本读取本地文件并在运行前检查权重。只接受新的输出文件名。不同设备和软件可能产生浮点差异。

## 干预位置与分数

[主实验](../../../tools/eval_book_13_4.py)使用 TransformerBridge，保持 Transformers 权重表示，不开启兼容模式。选头组原句的完整 logits 相对原生模型最大绝对误差约 0.0001374。每个名字连前导空格占一个词元，换名只改变一个输入位置。每组四对姓名，每对两个顺序、两种送出者，共 16 个变体。按列出的原句定义分数差 D，即原收件人 logit 减去原送出者 logit。交换送出者后计分方向不变。只比较两个名字，未统计全词表排名。

缓存 `blocks.L.attn.hook_z`，形状为批次、位置、头、头维度。在交换句上仅回填最后一个位置的一个头在输出投影之前的 64 个数。扫描 12 层 × 12 头，按选头组的平均 D 增量降序取前三名。编号从 0 开始。多头同时回填时，后层指定头上的自然更新会被覆盖。联合增量减去逐头增量之和只是描述这个干预的非加性。

[主记录](ioi.json)里 `scores` 与 `sentences` 同序，`positive` 为对应数值严格大于零的行数。`normal`、`swapped`、`patched`、`zeroed` 分别指原句、交换句、交换句回填三头、原句三头置零。`reverse` 交换回填方向，它与同行配对题存在确定关系，不能当新样本。`identity_error` 把交换句自身回填后与原计算相减。实际只在第一组挑选三头，第二组不重排。独立本机重跑主记录逐字节一致。

[交叉对照](../../../tools/check_book_13_4.py)是读完主实验后追加的探索。它从仓库已保存的主记录读取固定的头，交叉复用两组姓名和模板。四组[输出](crossed.json)里偶数下标对应原收件人先出现，奇数下标对应后出现。不得把它们合计当独立测试集。图由 `python3 tools/make_figs_13_4.py` 读取主记录生成。
