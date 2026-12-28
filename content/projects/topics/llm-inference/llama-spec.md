---
title: llama.cpp 里的投机解码
summary: 沿 llama.cpp 的服务代码追踪草稿、采样与交付。用两项分布枚举出相同目标分布下的两种接受率，再看分词、草稿长度与线程成本怎样限制收益。
points:
  - 从草稿模型到分词一致性
  - DSpark 在 llama.cpp 中的接入方式
  - 枚举目标先抽样与拒绝采样的差别
src: "[投机解码文档 docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/962e7fd/docs/speculative.md) · [common/speculative.h](https://github.com/ggml-org/llama.cpp/blob/962e7fd/common/speculative.h) · [llama-server 测试说明](https://github.com/ggml-org/llama.cpp/blob/962e7fd/tools/server/tests/README.md) · [DSpark 论文](https://arxiv.org/abs/2607.05147)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/spec-basics, llm-inference/dspark, llm-inference/llama-server, llm-inference/llama-vs-vllm]
tags: [投机解码, 草稿模型, DSpark, ngram, llama.cpp]
---

## 一次前向只出一个 token，太浪费

解码阶段每步都要把全部权重读一遍，却只产出一个 token（见 [Roofline]({{base}}/project/llm-inference/roofline/)）。投机解码的思路是：先让一个便宜的「草稿」一次猜出 γ 个 token，再让目标模型用一次前向验证这 γ+1 个位置，接受能对上的前缀。验证规则保证输出分布不变（推导见 [投机解码基础]({{base}}/project/llm-inference/spec-basics/)）。

llama.cpp 把这类方法做成可组合的 `--spec-type` 列表，`llama-server` 与 `llama-cli` 都支持（`docs/speculative.md`、`tools/server/README.md:290`）。这一页以当前仓库实现为准，讲清：有哪些实现、草稿与目标必须满足什么条件、DSpark 在 llama.cpp 里是怎么接的、以及接受率与草稿开销怎么算账。

## 两类实现：带草稿模型与 n-gram

{{fig:llama-spec-types|--spec-type 的全家桶：左边使用另训的草稿权重或模型附带的模块，右边是无额外模型的 n-gram 方案。}}

`docs/speculative.md` 与 `--spec-type` 参数列出 13 个值（默认 `none`）：

- **带草稿模型**：`draft-simple`（普通小模型草稿）、`draft-eagle3`、`draft-mtp`（模型自带 NextN/MTP 头）、`draft-dflash`、`draft-dflash2`、`draft-dspark`、`draft-lilicorr`。
- **无模型**：`ngram-cache`、`ngram-simple`、`ngram-map-k`、`ngram-map-k4v`、`ngram-mod`。`--spec-default` 会启用 `ngram-mod`（docs/speculative.md:287-296）。

几组关键差异（均来自 `docs/speculative.md`）：

| 实现 | 草稿怎么产生 | 需要额外模型 | 适合的场景 |
| --- | --- | --- | --- |
| draft-simple | 小模型逐 token 自回归 | 是（同词表） | 通用加速 |
| draft-eagle3 | 单层草稿，读目标模型隐藏状态；可选缩减词表 + d2t 映射 | 是（对应目标） | 通用，高接受率 |
| draft-mtp | 模型自带 MTP/NextN 头串链 | 模型内或外挂 | 带 MTP 训练的模型 |
| draft-dflash | 块扩散，一次前向出一整块，注入目标隐藏状态 | 是（对应目标） | GPU 友好、整块验证 |
| draft-dspark | DFlash 骨干 + Markov 头 + 置信头 | 是（对应目标） | 块内恢复部分自回归信号 |
| ngram-simple / map-* | 在已生成文本里找匹配的 n-gram 复制 | 否 | 代码改写、总结、重复内容 |
| ngram-mod | 共享哈希池：n-gram 哈希 → 下一个 token | 否（约 16 MB 池） | 推理复述、长重复 |

`ngram-mod` 用共享哈希池，所有槽位共用，所以不同请求之间也能互相受益（docs/speculative.md:225-260）。它和 `ngram-simple`、`ngram-map-k` 的差别分别在于：是否维护内部哈希表、存的是下一个 token 还是下一个 m-gram（262-270 行）。

## 草稿模型与分词一致性

草稿与目标必须能放在同一套 token 序列上工作，否则验证无从谈起。仓库里的检查在 `common/speculative.h` 的 `common_speculative_are_compatible(model_tgt, model_dft)`，用于比较两个模型的词表是否兼容。工程上的做法是让草稿**继承目标模型的分词器**：转换 EAGLE-3 / DFlash / DSpark 草稿时加 `--target-model-dir`，从目标模型目录读取分词器与需要的层索引（docs/speculative.md:16-68、109-158）。

带隐藏状态的草稿（EAGLE-3、DFlash、DSpark）还有两个特殊要求：

- **共享上下文与层输入**：llama.h 提供 `ctx_other` 字段（`include/llama.h:441-443`）把草稿上下文与目标上下文配对，并提供层输入缓冲接口 `llama_set_embeddings_layer_inp_dev`（llama.h:1218-1227）让草稿读取目标模型的中间层隐藏状态。DFlash/DSpark 解码器上下文需要 `ctx_other` 带层输入设备缓冲，否则无法接受预填的 embedding 行（`llama_supports_embd_row`，llama.h:1224-1227）。
- **词表缩减**：EAGLE-3 可选使用缩减词表加自己的 `lm_head`，再通过 `d2t` 表映射回目标词表（docs/speculative.md:16-20）。

## DSpark 在 llama.cpp 里的接入（已核实）

[DeepSpec](https://github.com/deepseek-ai/DeepSpec) 的 DSpark 草稿在 llama.cpp 里**有完整接入**，不是「未核实」项。依据在仓库的这几处：

1. **文档**：`docs/speculative.md:109-158` 单独有「DSpark (`draft-dspark`)」一节。DSpark 在 DFlash 的块扩散骨干上加一个半自回归的 **Markov 头**：草稿仍是一次前向出一整块，但块内每个位置的 logits 会被一个基于「前一个 token」的低秩项修正，并在图内按位置串起来，从而在保持每块一次解码的同时找回一些从左到右的信号（111-114 行）。
2. **枚举与头类型**：`include/llama.h:232-238` 定义 `LLAMA_DFLASH_VARIANT_DSPARK = 2`，与 DFLASH、DFLASH2、LILICORR 并列，用来区分「DFlash 骨干上的哪种头」。
3. **张量名**：`gguf-py/gguf/constants.py:1565-1573` 列出 DSpark 的张量：`DSPARK_MARKOV_W1`（markov head 的 prev-token embedding）、`DSPARK_MARKOV_W2`（bias projection）、`DSPARK_CONF_PROJ`（confidence head）、`DSPARK_JOINT_PROJ`（rnn markov head）、`DSPARK_MASK_EMBD`（per-slot mask embedding）、`DSPARK_MARKOV_CTX_MIX` / `DSPARK_MARKOV_CTX_NORM`（目标特征混合与归一化）。对应的 HF 张量映射在 `gguf-py/gguf/tensor_mapping.py:1909-1918`。
4. **驱动的类型匹配**：`draft-dflash` 会用「头对应的驱动」跑 DFlash2 / DSpark / LiliCorr 草稿；但显式指定其他类型时必须匹配头——`draft-dspark` 需要 Markov 头，不匹配时投机解码不会初始化（docs/speculative.md:77-80）。不指定 `--spec-type` 时会从草稿 GGUF 元数据推断类型（`common_speculative_types_from_gguf`，speculative.h）。

使用方式（docs/speculative.md:118-158）：

```bash
# DeepSpec 检查点（示例名：deepseek-ai/dspark_qwen3_4b_block7）
python convert_hf_to_gguf.py deepseek-ai/dspark_qwen3_4b_block7 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DSpark.gguf
llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 7 -fa on --jinja
```

- `--spec-draft-n-max` 会被截断到草稿模型训练时的块大小（示例名里的 `block7` 暗示 7，但请以模型卡与运行时日志为准）。
- `--spec-draft-p-min P` 用草稿的**置信头**提前截断：预测接受率低于 P 的位置之后不再草拟（默认 0 表示不启用，>0 需要草稿带置信头）。
- 特殊来源：Inkling 2 把 DSpark 草稿作为 `mtp.safetensors` 放在模型目录，用 `convert_hf_to_gguf.py --dspark` 导出；speculators 格式的 DSpark 草稿同样可转。当前只支持 Qwen3 骨干的草稿，其他骨干（如 Gemma4）文档标注为计划中。
- **实测口径要区分**：仓库 CI 的 compact 套件用 `Qwen3-4B-Q4_K_M` 目标（2.326 GiB）与 `dspark-Qwen3-4B-Q4_K_M.gguf` 草稿（544.453 MiB），在 GB10 runner 上三次运行的平均接受率 **0.3367**、平均接受长度 **3.3246**（[仓库测试说明](https://github.com/ggml-org/llama.cpp/blob/962e7fd/tools/server/tests/README.md)；测试通过的下限比这个参考值低 6 个百分点与 0.2 个 token）。这是特定目标/草稿/硬件上的测试数据，不是对其他模型的承诺。

## 一次投机步的流程

先把验证与回滚的账走一遍，再看加速比公式。`common/speculative.h` 暴露给服务器/CLI 的接口是四个调用：`common_speculative_begin`（新请求开始）、`common_speculative_process`（把目标模型刚算过的 batch 喂给草稿实现，DFlash/DSpark/EAGLE-3 从中拿隐藏状态）、`common_speculative_draft`（为各序列生成 `n_max` 个草稿 token 并写入 draft params）、`common_speculative_accept`（告诉草稿实现目标接受了多少个 token）。目标模型把「已接受的 token + 草稿 token」拼成一个验证 batch 做一次前向，逐位比较采样结果，接受最长匹配前缀，再由验证输出补一个目标 token；被拒绝的草稿位置从 KV 里截掉，草稿侧同步回滚状态（`llama_memory_seq_rm(ctx_dft, ...)`，`common/speculative.cpp:827`）。

{{fig:llama-spec-flow|一次投机步：草稿生成 γ 个 token → 目标一次前向验证 → 接受前缀追到 KV → 拒绝部分丢弃并回滚。}}

### 两个采样器各自决定什么

读 [server-context.cpp](https://github.com/ggml-org/llama.cpp/blob/962e7fd/tools/server/server-context.cpp) 时，先找到 `use_rejection`。排除基准专用的合成验证和重放，服务端还要同时满足请求启用相应验证、草稿提供非空提议分布两个条件，才会调用带 rejection 后缀的验证函数。另一条路径也能处理随机目标。

在 [common/sampling.cpp](https://github.com/ggml-org/llama.cpp/blob/962e7fd/common/sampling.cpp) 的 `common_sampler_sample_and_accept_n` 中，每一步先通过目标采样器选一个编号，接受这个编号并写进结果。随后才比较它与草稿是否一致。两者不同就停止使用剩余草稿，**保留的仍是刚才的目标抽样**。草稿取最大值并不要求目标也取最大值。

若有提议分布且选择标准拒绝采样，则用目标与实际提议的概率比决定是否接受，拒绝时按正残差归一化后重抽。两条路径的区别可以用一个二元词表精确算出来。目标 P 给 A、B 的概率为 3/5 和 2/5。独立抽样后按相等判断时，命中率为 $\sum_x P(x)Q(x)$。标准拒绝采样的接受率为 $\sum_x\min(P(x),Q(x))$。

```python
from fractions import Fraction as F

p = (F(3,5),F(2,5))
for q in [(F(1),F(0)), p, (F(1,5),F(4,5))]:
    overlap = sum(min(a,b) for a,b in zip(p,q))
    same = 0
    sent = [0,0]
    for draft,b in enumerate(q):
        for target,a in enumerate(p):
            sent[target] += a*b
            if draft == target:
                same += a*b
    assert tuple(sent) == p
    print("草稿猜 A", q[0], "独立命中", same,
          "标准接受", overlap, "目标抽样交付 A", sent[0])

reach = [F(4,5),F(2,5),F(1,10)]
print("条件率", list(map(str,[a/b for a,b in zip(reach,[F(1)]+reach)])))
print("平均交付",1+sum(reach))
```

```output
草稿猜 A 1 独立命中 3/5 标准接受 3/5 目标抽样交付 A 3/5
草稿猜 A 3/5 独立命中 13/25 标准接受 1 目标抽样交付 A 3/5
草稿猜 A 1/5 独立命中 11/25 标准接受 3/5 目标抽样交付 A 3/5
条件率 ['4/5', '1/2', '1/4']
平均交付 23/10
```

第一行的草稿总猜 A，两种接受率相等。第二行让草稿也按目标概率随机抽样。两份独立样本碰巧一样的概率只有 13/25，标准拒绝采样却能接受所有草稿。第三行改为更常猜 B，命中率和标准接受率又都发生变化。三行里独立匹配实际交付 A 的概率始终是 3/5。

这里仅用 Python 3.12.16 枚举概率，没有调用 llama.cpp。拿自己的构建做验收时，在可控前缀下分别统计最终编号与连续命中次数。匹配率上升不代表目标分布一定保持。若不匹配时把刚抽到的目标编号也扔掉再抽一遍，会引入额外偏差。

`--spec-draft-sampling probabilistic` 的可用性取决于草稿实现。对应版本文档分别举出 DFlash2 和 Inkling 2 的 DSpark 草稿。`--spec-draft-p-min` 对带有相应置信度头的 DSpark 可限制送去验证的长度，不能把这个概率阈值当作直接授权某个词元进入最终输出。

## 接受率与草稿开销：什么时候划算

{{fig:llama-spec-speedup|加速比随逐位接受率 α 与草稿成本 c 变化：γ=3 时，α 越大、c 越小越划算；c 大时投机可能反而更慢。}}

固定每轮提 $\gamma$ 枚草稿。若每到一个位置的条件接受率都是 $\alpha$，在没有提前结束的条件下，一轮期望产出为 $1+\alpha+\cdots+\alpha^{\gamma}$。若验证与普通解码一步同价，且每个串行草稿步另花基线的 c 倍时间，则加速比为

$$S(\alpha,\gamma,c)=\frac{1+\alpha+\cdots+\alpha^\gamma}{1+\gamma c}.$$

块草稿的一次完整用时需要单独测量，不能拿单个自回归词元的成本直接替换。n-gram 也有固定匹配成本，参见[逐轮重放]({{base}}/project/llm-inference/ngram-lookahead/)。

**CPU 上的隐藏成本是线程竞争。** 草稿模型与目标模型跑在同一批 CPU 线程上时，草稿前向会直接吃掉目标的时间：如果目标 20 tok/s、草稿 200 tok/s，则 c = 0.1；如果草稿只得 40 tok/s，c 就变成 0.5，此时若 α=0.6、γ=3，下面的模型给出 0.87 倍，已经减速。这就是参数 `--spec-draft-threads`、`--spec-draft-threads-batch`、`--spec-draft-cpu-mask`、`--spec-draft-cpu-range` 存在的原因（docs/speculative.md:330 起）：可以把草稿放到更少的线程或绑到特定核上。草稿模型放 GPU 还是 CPU 用 `--spec-draft-ngl`（别名 `-ngld`）与 `--spec-draft-device` 控制（默认 auto）。

其他参数与默认值（`common/common.h:350-359`）：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--spec-draft-n-max` | 3 | 每次最多草拟多少 token |
| `--spec-draft-n-min` | 0 | 至少用多少草稿 token |
| `--spec-draft-p-split` | 0.10 | 草稿拆分/采样概率（参数名 split probability） |
| `--spec-draft-p-min` | 0.00 | 贪心模式的最低概率阈值；DSpark 用置信头截断 |
| `--spec-draft-sampling` | greedy | 在支持的草稿路径可选 `probabilistic`，还需检查是否实际提供提议分布 |
| `--backend-sampling` | enabled | 目标端采样支持时放到后端执行（实验） |

## 自己算一遍：加速比与草稿体积

```python
def speedup(alpha, gamma=3, c=0.2):
    accepted = sum(alpha ** i for i in range(1, gamma + 1))
    return (1 + accepted) / (1 + gamma * c)


for c in (0.05, 0.2, 0.4):
    row = "  ".join(f"a={a:.1f}: {speedup(a, 3, c):.2f}x" for a in (0.3, 0.5, 0.7, 0.9))
    print(f"c={c:.2f} -> {row}")

target_tps, draft_tps = 20, 200
c = target_tps / draft_tps
print(f"target {target_tps} tok/s, draft {draft_tps} tok/s -> c = {c:.2f}")
print(f"alpha=0.6, gamma=3, c={c:.2f} -> {speedup(0.6, 3, c):.2f}x")

slow_draft = target_tps / 40
print(f"draft 只得 40 tok/s -> c = {slow_draft:.2f}, alpha=0.6 -> {speedup(0.6, 3, slow_draft):.2f}x")

target_gib = 2.326
draft_gib = 544.453 / 1024
print(f"DSpark CI: draft {draft_gib:.2f} GiB / target {target_gib:.2f} GiB = {draft_gib / target_gib:.1%}")

```

```output
c=0.05 -> a=0.3: 1.23x  a=0.5: 1.63x  a=0.7: 2.20x  a=0.9: 2.99x
c=0.20 -> a=0.3: 0.89x  a=0.5: 1.17x  a=0.7: 1.58x  a=0.9: 2.15x
c=0.40 -> a=0.3: 0.64x  a=0.5: 0.85x  a=0.7: 1.15x  a=0.9: 1.56x
target 20 tok/s, draft 200 tok/s -> c = 0.10
alpha=0.6, gamma=3, c=0.10 -> 1.67x
draft 只得 40 tok/s -> c = 0.50, alpha=0.6 -> 0.87x
DSpark CI: draft 0.53 GiB / target 2.33 GiB = 22.9%
```

## 基准测试用的合成接受率

`--spec-synth-rates` 与 `--spec-synth-len` 只适合压测吞吐与调度。它们可以绕过真实验证，生成结果不能用作模型质量或分布检查。前者要求每一项给出「前 k 个草稿全部通过」的概率，长度等于有效最大草稿数，各值在 0 与 1 之间且单调不增。

回看第一段程序最后两行。若三项写为 0.8、0.4、0.1，那么第一位通过的概率是 0.8，在第一位通过后第二位也通过的概率是 0.5，已过两位后第三位通过的概率才是 0.25。加上每轮固定的一枚，平均交付 $1+0.8+0.4+0.1=2.3$。直接把三个输入当作逐位条件概率会低估长度。

若使用 `--spec-synth-len L`，则给定的是含目标词元的平均长度。对最大长度 K，L 的合法范围为 $[1,K+1]$，服务端求常数条件率 p 使 $p+p^2+\cdots+p^K=L-1$。两个选项只能选一个。即使平均长度一样，逐位置分布也可能不同。

## 常见误区

1. **草稿越小越好。** 小模型便宜但接受率低；草稿成本 c 与接受率 α 要一起看，CPU 上 c 往往被线程竞争放大。
2. **草稿与目标词表不一致也能用。** 共享词表是硬前提；EAGLE-3 的缩减词表也要通过 d2t 映射回目标词表。
3. **DSpark 在 llama.cpp 里没接入。** 已核实接入：`draft-dspark`、`LLAMA_DFLASH_VARIANT_DSPARK`、DSpark 张量常量与转换路径都在仓库里（docs/speculative.md:109、llama.h:237、constants.py:1565）。
4. **以为投机解码总能加速。** 草稿成本高、接受率低（或批已很大、已接近算力受限）时会变慢。
5. **把 CI 的接受率数字当通用结论。** 0.3367 / 3.3246 是特定目标、草稿、量化与 GB10 硬件上的测试数据。

下一步：[选型：什么时候用 llama.cpp]({{base}}/project/llm-inference/llama-vs-vllm/) 把 llama.cpp 与 vLLM 放在同一张决策图上。
