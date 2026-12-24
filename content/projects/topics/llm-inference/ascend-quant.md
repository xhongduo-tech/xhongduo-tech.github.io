---
title: 昇腾量化路径：W8A8、W4A8 与精度
summary: 昇腾的量化不是把 GPU 的 GPTQ/AWQ 搬过来，而是围绕 Cube 的整数/微缩放通路重建的一套管法：ModelSlim 产出逐权重的量化说明、LLM-Compressor 走 compressed-tensors、原生 FP8 只在有 FP8 matmul 的卡上直接服务；每个算法注册成 (quant_type, layer_type) 的 scheme，权重在加载后要转 FRACTAL_NZ，所以「量化对象」与「硬件通路」必须对得上。
points:
  - 昇腾友好的量化组合
  - 量化算子怎么落到达芬奇单元上
  - 精度对齐与常见偏差
src: "[vllm-ascend 量化指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/quantization.html) · [vllm-ascend 量化适配文档](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/quantization.html) · [vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend) · [ModelSlim](https://gitcode.com/Ascend/msmodelslim) · [LLM-Compressor](https://github.com/vllm-project/llm-compressor)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/ascend-attention, llm-inference/ascend-graph, llm-inference/quant-algos, llm-inference/quantization, inference-deployment/ascend-migration]
tags: [昇腾, 量化, W8A8, W4A8, MXFP4, 精度对齐]
---

## 场景：32B 模型塞不进两张 64 GiB 卡

一个 32B 的稠密模型，FP16 权重约 64 GB；两张 64 GiB 的卡按 0.92 的预算只有约 118 GB 可用，权重占掉一半多，KV cache 与激活只剩几十 GB，长上下文一开就 OOM。最直接的解法是量化：W8A8 把权重压到 32 GB 左右，W4A8 压到 16–20 GB，多出来的显存换并发。

问题在于：在昇腾上，量化不是「下载一个 AWQ/GPTQ 权重直接加载」就完事。原因是**量化方法必须与硬件通路对得上**——Cube 单元吃什么精度、权重以什么布局存在显存、激活的 scale 是启动期算好还是每个 token 现算，这三件事都由昇腾决定。这一页从这三件事反推昇腾上的量化方案。

## 三条来路：checkpoint 里写了什么

{{fig:ascend-quant-paths|三条来路：ModelSlim 产出的权重（加 --quantization ascend）、LLM-Compressor 的 compressed-tensors（自动识别）、原生 FP8 checkpoint（按 fp8_mode 选 MXFP8 或 native）。}}

**其一，ModelSlim（官方推荐）**。仓库 `msmodelslim`（昇腾为加速设计的压缩工具，文档给的是 26.0.0 分支）产出量化权重，附带一个 `quant_model_description.json`，逐权重声明类型。开发文档给了一个真实片段：

```json
{
  "model.layers.0.linear_attn.in_proj_qkvz.weight": "W8A8_DYNAMIC",
  "model.layers.0.linear_attn.in_proj_qkvz.weight_scale": "W8A8_DYNAMIC",
  "model.layers.0.linear_attn.in_proj_qkvz.weight_offset": "W8A8_DYNAMIC",
  "model.layers.0.linear_attn.out_proj.weight": "FLOAT",
  "model.layers.0.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC"
}
```

这个文件的意义是**逐权重的精度说明书**：哪些层量化、哪些层保留 FLOAT（如 `out_proj`、norm、gate）、每个量化权重带几个伴随张量（`weight_scale`、`weight_offset`）都写清楚。加载时用 `--quantization ascend`（离线是 `quantization="ascend"`）启用 `AscendModelSlimConfig`，它会读这份说明并为每个权重模块选对应的 `quant_method`。**代价**是要自己跑量化（还要准备校准集与反校准提示词，文档示例里各 50 条），而且**必须先有足够内存**——量化过程本身要加载原始权重。**什么时候不该用**：如果只是试用，可以直接下载社区已量化好的权重（文档给了 Kimi-K2-Instruct-W8A8 的 ModelScope 链接）。

**其二，LLM-Compressor**。走 `compressed-tensors` 格式，支持的能力写在 `vllm_ascend/quantization/configs/compressed_tensors_config.py`，好处是**不需要额外加 `--quantization` 参数**（自动识别），代价是覆盖的算法集合是两份工具的交集。开发文档给的例子是 dense 与 MoE 的 `w8a8_int8_dynamic`。

**其三，原生 FP8 checkpoint**（例如 `config.json` 里写 `"quant_method": "fp8"` 且带 `weight_block_size` 的模型）。这类权重「按发布原样服务」，由 `--additional-config` 里的 `fp8_mode` 决定怎么执行：

| `fp8_mode` | 设备上保留的权重量化形态 | 用的矩阵乘 |
| --- | --- | --- |
| `mxfp8`（默认） | 加载时重量化成 MXFP8，每 32 个元素一个 E8M0 scale | MXFP8 matmul / grouped matmul |
| `native` | 保留 checkpoint 的 128×128 分块，一个 float32 scale 每块 | block-wise FP8（G-B）matmul |

文档把话说明白了：`mxfp8` 是默认因为目前更快；`native` 保布局但性能仍在优化，等差距消失后 `native` 会成为唯一路径，两个开关与 MXFP8 实现都会废弃。**两条都需要 FP8 matmul 的硬件**：A2 / A3 与 Atlas 300I Duo 会在启动时拒绝这类 checkpoint——理由也写在文档里：把它反量化成模型 dtype 再走未量化 GEMM 会让权重占用翻倍，「这不是 checkpoint 承诺的东西」。所以这些卡上要么服务 BF16 版，要么用 ModelSlim / LLM-Compressor 重做量化。同理，**只有 block-wise 的 FP8 被支持**（per-tensor / per-channel scale 的原生 FP8 还没有昇腾执行路径）。

## 方案矩阵：哪些组合在昇腾上真有实现

开发文档把已注册的算法列成了一张表，加上代码里 `methods/` 目录的分组（`w8a8/`、`w4a8/`、`w4a4/`、`wna16/`、`kv_cache/`），可以整理成：

| 方案 | 权重 | 激活 | 特点 |
| --- | --- | --- | --- |
| `W4A16` / `W8A16` | INT4（per-group）/ INT8（per-channel） | FP16/BF16 | 只压权重，矩阵乘仍按 fp16 做；MoE 专家层 / 线性层 |
| `W8A8` | INT8 per-channel | INT8 per-tensor（静态） | 精度稳、性能好，但要校准集 |
| `W8A8_DYNAMIC` | INT8 per-channel | INT8 per-token（动态） | 每 token 现算 scale，抗离群值；Node 上最常见的起点 |
| `W4A8_DYNAMIC` | INT4 per-channel | INT8 per-token（动态） | 权重量化更狠；MoE 支持 ModelSlim 与 LLM-Compressor 两种权重格式 |
| `W4A4_FLATQUANT_DYNAMIC` | INT4 | INT4 | 先用 FlatQuant 做激活平滑，再 4 位动态量化 |
| `W8A8_MIX` | INT8 | 静态/动态混合 | PD 混部用（两侧动态）或 PD 分离用（P 动态、D 静态） |
| MXFP 系（`W4A4_MXFP` / `W4A8_MXFP` / `W8A8_MXFP8`） | 4/8 位 + E8M0 微缩放 | 对应 | 面向支持微缩放矩阵乘的新硬件 |
| `fp8` / `fp8_block` | FP8 e4m3 + block scale | 对应 | 原生 FP8 checkpoint 的两条路径 |

读这张表有两个要点。**第一，**「量化方案」不是只选比特数，而是选「权重量化方式 × 激活量化方式 × 粒度 × 静态/动态」四元组；**第二，**代码里按 `(quant_type, layer_type)` 注册（`@register_scheme("W4A8_DYNAMIC", "moe")` 与同名的 `"linear"` 各一个类），所以「某模型能不能吃这个方案」取决于 linear / MoE / embedding / attention 四类层是否都实现了。无论如何，embedding 通常不量化，注意力层的 KV 量化是另一套（见下文 `--kv-cache-dtype`）。

## 三个钩子：量化方法在 vLLM 里的形状

{{fig:ascend-quant-flow|vLLM 给量化方法只留三个钩子：create_weights 建参数、process_weights_after_loading 做后处理、apply 跑前向；昇腾要补的是布局转换与融合算子。}}

这与上游 vLLM 的量化接口完全一致（`QuantizationConfig.get_quant_method` → 每层的 `LinearMethod` / `FusedMoEMethod`），所以**复用的接口，替换的是实现**：

1. **`create_weights`**：按 `quant_type` 建 `weight` 与伴随的 `weight_scale` / `weight_offset`（MoE 还有每个专家的 scale）。这一步决定「显存里长什么样」。
2. **`process_weights_after_loading`**：后处理——转置、格式转换、预计算 scale、打包（比如 INT4 打包成 int32）。昇腾最关键的是**转 FRACTAL_NZ**：`vllm_ascend/quantization/nz.py` 把这类 cast 收成命名配方（`NzCastSpec`），用 `torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_NZ, ...)` 完成，并解释了为什么必须统一——`npu_format_cast` 的 C0 分块由 dtype 推出来（会得到 `FRACTAL_NZ_C0_16` 这样的变体），而 `copy_` 会拒绝内部格式不一致的张量，**任何重建权重的地方（EPLB 搬家、权重新载）必须重复同样的 cast**，否则就报错或悄悄走慢路径。
3. **`apply`**：激活量化 + 量化矩阵乘（放 asc；带 `fp8`/MXFP 时走对应算子），MoE 侧则是 grouped matmul（`csrc/moe/grouped_matmul_situ_quant` 系列）。

**代价**：这三步里有一步在启动期很贵——大模型转 NZ 与预计算 scale 要过一遍所有量化权重，启动时间与权重体积成正比；**收益**在 decode 的每一步：权重带宽降了，Cube 走整数/FP8 通道。**什么时候不该用**：如果服务是「一次加载、几百步就关」的离线批处理，启动期的格式转换可能抵消收益。

## 静态还是动态：为什么默认是动态

把上面的实验跑一遍就知道为什么 `W8A8_DYNAMIC` / `W4A8_DYNAMIC` 是默认档：它们对离群值更稳。

{{fig:ascend-quant-snr|同一份正态数据、同样的对称 int8：直观上 per-tensor 与 per-token 只差 1 dB；一旦有一列离群（乘 40），per-tensor 掉到 22 dB 而 per-token 还有 27 dB。}}

```python
import math
import random

random.seed(7)
x = [[random.gauss(0.0, 1.0) for _ in range(512)] for _ in range(12)]
big = [[v * 40 if j == 0 else v for j, v in enumerate(row)] for row in x]

def qt(t):                      # 整个张量共用一个 scale（静态 per-tensor）
    s = max(abs(v) for row in t for v in row) / 127.0
    return [[round(v / s) * s for v in row] for row in t]

def qtok(t):                    # 每行一个 scale（动态 per-token）
    out = []
    for row in t:
        s = max(abs(v) for v in row) / 127.0
        out.append([round(v / s) * s for v in row])
    return out

def snr(a, b):
    num = sum(v * v for row in a for v in row)
    den = sum((v - w) ** 2 for ra, rb in zip(a, b) for v, w in zip(ra, rb))
    return 10 * math.log10(num / den)

for name, ref, got in [("per-tensor 正态", x, qt(x)), ("per-token 正态", x, qtok(x)),
                       ("per-tensor 含离群列", big, qt(big)), ("per-token 含离群列", big, qtok(big))]:
    print(f"{name:20s} SNR = {snr(ref, got):5.1f} dB")
```

```output
per-tensor 正态        SNR =  42.1 dB
per-token 正态         SNR =  43.0 dB
per-tensor 含离群列      SNR =  22.1 dB
per-token 含离群列       SNR =  26.9 dB
```

这段代码复算的是「量化步长由谁决定」这一件事：对称 int8 的步长是 $\Delta = \max|x|/127$，误差近似均匀分布，方差 $\Delta^2/12$。per-tensor 的 `max` 由整张量（包括离群值）决定，于是正常值的步长被离群值撑大，量化噪声随 $\Delta$ 一起放大；per-token 把 `max` 缩到单行，离群值只伤它所在的那一行。

**口径提醒**：SNR 只是一个玩具指标，**不能**直接预测模型精度。真正影响端到端精度的是：哪些层被量化（`out_proj`、norm、gate 保留 FLOAT 是有原因的）、MoE 的 scale 布局、注意力与 KV 量化的叠加、以及长上下文时的误差累积。两份结论都必须用任务指标验证。

**代价**：动态量化每 token 要做一次求 max 与缩放，多一次规约（在融合算子里可以合并——`rms_norm_dynamic_quant` 就是把 norm 与 INT8 量化合进一个核）；**什么时候不该用**：如果激活分布稳定且已校准，静态 per-tensor（`W8A8`）更快，把这次规约省掉。

## 落到达芬奇：量化算子对硬件的三个要求

第一，**要有对应的矩阵乘通路**。W8A8 / W4A8 的权重是整数、激活是 INT8，Cube 吃 INT8；MXFP4/MXFP8 是微缩放格式，只有新硬件上有对应矩阵乘；原生 FP8 需要 FP8 matmul，A2/A3 没有。这不是软件写没写的问题，是通路在不在的问题——所以相关代码用能力位门控（`HardwareCapability` 里能看到 `CANN_MEGAMOE_MXFP`、`DEEPGEMM_MEGA_MOE`、`DSV41_PACKED_CACHE` 之类与量化相关的位）。

第二，**布局要对**。量化权重以 FRACTAL_NZ 进 Cube，scale 也要按算子期望的形状排（per-channel、per-token、block-wise、microscaling 的 E8M0 组都不同）。文档里那条关于 `--tensor-parallel-size` 的警告就是这层耦合的结果：`native` 的 block scale 描述不了小于一个 128×128 tile 的分片，所以每个 per-rank（以及每个复制）维度都必须落在整数个 128 宽的 tile 上——像 shared-expert 的 `gate_up_proj` 这种窄层，只能把 TP 调小，否则启动期直接报错（文档说得很清楚：显式开关下宁可报错也不悄悄改数）。

第三，**KV 量化是另一条线**。KV cache 的精度由 `--kv-cache-dtype` 决定，与权重量化独立：

- **C8（INT8 KV）**：在 `attention_v1.py` 里由 `enable_c8_quant` 控制；若权重不是浮点、且既没开 C8 也没开 MXFP8/QFA INT8，构造函数会**直接抛错**并列出期望的取值（`QK_INT8_DYNAMIC_V_INT8`、`C8` 或 `--kv-cache-dtype mxfp8`）。读这段就拿得到「不支持的组合会被拦住」的证据。
- **QFA INT8 分页注意力**：能力位 `QFA_INT8_PAGED_ATTENTION` 的注释写明「融合 INT8 GQA 算子只给 A2/A3 架构提供 kernel」，也就是说这条路径在新硬件上不一定有。
- **MXFP8 KV**：`--kv-cache-dtype mxfp8`，与权重走同一条微缩放家族。

## 精度对齐怎么做

量化与浮点的差距必须用同一套口径去量。昇腾上可行的步骤是：

1. **固定输入与解码**：`temperature=0` 的贪心解码 + 固定随机种子；对比「BF16 权重」与「量化权重」在同一 prompt 集合上的输出。
2. **分层看**：逐层（或逐权重）算 cosine / 相对误差，定位是注意力、MLP 还是 MoE 专家层偏差大；这一步用工具（`msprobe_guide` 在仓库开发文档里）或简单的 golden 对比都行。
3. **看任务指标**：困惑度、准确率、对长上下文的召回；**不要**只看单个例子的 token 一致率。
4. **固定其它变量**：图模式开/关、确定性环境变量（`HCCL_DETERMINISTIC` 等）都会影响数值；比较两组量化方案时，两条路要各自固定同一套环境。
5. **看硬件是否在支持下限内**：支持矩阵里 W4A4 / W4A8 / W8A8 与其他特性的交叉项有不少 ❌/❔（例如 W4A4 与 EPLB 交叉为 ❌），照矩阵配而不是照直觉配。

常见的偏差来源可以按「越靠前的越常遇到」排：校准集与业务分布不匹配（静态量化特有）→ 激活离群值（动态量化缓解但不消除）→ 未量化的层被误量化（要看 `quant_model_description.json` 的 FLOAT 列表）→ 注意力/KV 的量化叠加误差 → 图模式与非图模式的浮点顺序差异（这类差异通常很小，但会被误判为量化问题）。

## 常错的地方

1. **「量化格式跟 GPU 一样」**——昇腾的主力是 ModelSlim 产出的 `W8A8_DYNAMIC` / `W4A8_DYNAMIC` 与 MXFP 家族；GPTQ/AWQ 权重不是这里的默认路径。
2. **「原生 FP8 权重直接跑」**——需要 FP8 matmul；A2/A3 与 300I Duo 启动期就会拒绝。
3. **「W4A8 就是把权重变 4 位」**——还要求激活动态 INT8、权重转 NZ、MoE 的 grouped matmul 与 scale 布局配套；少一样都跑不到预期速度。
4. **「SNR 高就一定精度好」**——SNR 只看线性层的一角；最终要看逐层误差与任务指标。
5. **「量化了就不用再看显存」**——权重省下的显存正好会被 KV cache 吃掉（并发上去），KV 的量化是另一条开关。

下一步：权重与 KV 都能压到合适大小之后，剩下的延迟大头在「预填充与解码互相干扰」——[昇腾上的 PD 分离与 KV 传输]({{base}}/project/llm-inference/ascend-pd/)接着讲怎么把两阶段拆开、KV 怎么跨节点搬。
