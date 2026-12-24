---
title: 从 GPU 迁移到昇腾
summary: 迁移不是「换一块卡重跑」，而是四件事依次成立：权重能被加载、参数在昇腾上有效、输出与基线一致、同口径下性能达标；每加一个开关就重跑一次对齐，不支持的特性先找替代方案再谈上线。
points:
  - 迁移检查清单
  - 精度与性能对齐
  - 不支持特性的替代方案
src: "[vLLM-Ascend 量化指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/quantization.html) · [支持特性](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_features.html) · [设备选择](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/device_selection.html) · [vLLM-Ascend FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [inference-deployment/ascend-setup, inference-deployment/ascend-serve, inference-deployment/ascend-production, inference-deployment/model-prep, inference-deployment/acceptance, llm-inference/ascend-tuning, llm-inference/ascend-quant, llm-inference/vllm-ascend-arch]
tags: [昇腾, 迁移, 精度对齐, 性能对齐, 量化, 替代方案]
---

## 场景：GPU 上跑得很好的配置，迁到昇腾要重做哪几件事

一套在 NVIDIA 机器上稳定运行的部署，原样搬到达芬奇卡上，会依次撞到四堵墙：

1. **加载墙**：GPU 上量化好的权重（AWQ、GPTQ、某种 FP8 打包格式）到了昇腾要么加载报错，要么加载成功但没有对应内核。
2. **参数墙**：块大小、注意力后端名字、环境变量、`--device-ids` 的含义都变了，照抄会静默失效或启动失败。
3. **精度墙**：换硬件后数值路径不同，贪心解码下可能出现首 token 就分叉的情况，要能判断偏差来自权重、图模式还是量化。
4. **性能墙**：吞吐与延迟的对比口径不同，拿「GPU 峰值吞吐」对「昇腾某个配置的均值」很容易得出错误结论。

本页把四堵墙拆成可执行的清单、对齐方法与替代方案；排查签名与性能对比口径的细节在 [踩坑、迁移清单与性能对比]({{base}}/project/llm-inference/ascend-tuning/)，软硬件栈与适配层的原理在 [昇腾软硬件栈]({{base}}/project/llm-inference/ascend-stack/) 与 [vllm-ascend 架构]({{base}}/project/llm-inference/vllm-ascend-arch/)。版本与命令以 vllm-ascend `853b568`（`v0.35.0rc1` 文档，2026-12-23）为参照，**每条命令先在你的环境里验证**；性能数字标注为示例量级。

## 迁移检查清单：五个阶段，每层独立验收

{{fig:ascend-migration-checklist|五个阶段：环境 → 权重 → 参数 → 精度 → 性能；前一层不过不进下一层，配套的检查项写在每格下面。}}

**① 环境。** 先对齐版本带（vLLM、vllm-ascend、CANN、torch_npu 一起换），跑 `npu-smi info`、`python3 collect_env.py` 与最小 import 检查（`import torch, vllm, vllm_ascend; assert torch.npu.is_available()`），并确认启动日志里出现 `Platform plugin ascend is activated`。具体步骤见[环境搭建]({{base}}/project/inference-deployment/ascend-setup/)。

**② 权重与量化。** 先回答「这份权重的量化格式，昇腾有没有对应内核」：

- **ModelSlim 产出**：启动加 `--quantization ascend`（`feature_guide/quantization.md:137-152`）。
- **LLM-Compressor 产出**：不需要加 `--quantization` 参数（同一节原文）。
- **原生 FP8 checkpoint**：不需要再量化一步，但执行方式由 `--additional-config` 的 `fp8_mode` 决定，默认 `"mxfp8"`（把权重重量化到 MXFP8，每 32 个元素一个 E8M0 scale），可选 `"native"`（保留 checkpoint 的 float8 权重与 128×128 块缩放走原生 matmul）；文档说明 `"mxfp8"` 目前更快，两者与 MXFP8 实现都会在原生成路径优化后删除（`additional_config.md` 的 `fp8_mode` 行）。
- **GPU 上产出的其它格式**（如 AWQ/GPTQ 等）：本仓库的量化指南只覆盖 ModelSlim、LLM-Compressor 与原生 FP8 三条路；没有对应内核的格式大概率要**用 ModelSlim 重新量化**。这是迁移里最常见的一次返工，建议先做这一步再谈调优。
- **硬件限制**：Atlas 300I Duo 上 ModelSlim 后端不支持 W4A4 与 W4A8（`quantization.md`）。
- **精度档位口径**（FAQ 24）：BF16 精度最好、显存最大；W8A8 是精度与显存的平衡；W4A8/W4A4 最省显存但有精度代价。**建议先用 BF16 跑通基线**，再决定量化——这也是精度对齐能分得清偏差来源的前提。

另外把模型侧的两件老问题一并核对：权重哈希与来源记录、分词器与 chat template 与训练一致（方法见[模型准备]({{base}}/project/inference-deployment/model-prep/)）。它们在昇腾上不会因为换硬件而自动变对。

**③ 启动参数。** 把 GPU 部署模板逐项过一遍，最常见要改的是这几条：

| GPU 模板里的写法 | 昇腾上的处理 |
| --- | --- |
| `--block-size 16`（或 64） | 去掉：昇腾注意力后端只声明 128（`attention_v1.py:206-207`），平台在 `platform.py:1177` 归一化 |
| `VLLM_ASCEND_*` 环境变量 | 全部改写成 `--additional-config` 键；旧的已从运行时移除（`additional_config.md:9-13`） |
| FlashInfer / FA3 等后端名 | 换成昇腾的注意力后端（`attention_v1`、`mla_v1`、`sfa_v1` 等，见 `graph_mode.md` 的后端支持表） |
| 靠 `device_ids` / `CUDA_VISIBLE_DEVICES` 选卡 | 换 `ASCEND_RT_VISIBLE_DEVICES` + `--device-ids`（Ray 下用 placement group，`device_selection.md`） |
| 并行参数 | `--tensor-parallel-size` / `--pipeline-parallel-size` / `--data-parallel-*` / `--enable-expert-parallel` 语义一致；多机见[服务部署]({{base}}/project/inference-deployment/ascend-serve/) |
| 图模式调参 | 默认 `FULL_AND_PIECEWISE`；排错先 `--enforce-eager`，MLA 与图模式同开时头数约束见 FAQ 13 |

还有几个昇腾侧的旋钮容易在迁移时被忽略：`--additional-config` 的 `pa_shape_list` 能把中等并发下的注意力从 FIA 切到 PA（FAQ 25，官方说明是临时旋钮）；混合 GDN/KDA 模型共享长前缀命中低时可试 `--prefix-cache-retention-interval None`（FAQ 27）；`enable_cpu_binding` 默认就是 `True`（ARM 服务器上的昇腾原生 CPU 绑定）。

**④ 精度对齐。** 先锁定基线：GPU 与昇腾都用 **BF16 + eager（`--enforce-eager`）+ 贪心采样（`temperature=0`）**，同一组 prompt、同一个 `max_tokens`、同一 chat template。然后逐项加开关，一次只加一项（图模式 → 量化 → PD 分离），每加一项重跑一次对齐。要确定性，除贪心外还要按 FAQ 15 设四个变量：`LCCL_DETERMINISTIC=1`、`HCCL_DETERMINISTIC=true`、`ATB_MATMUL_SHUFFLE_K_ENABLE=0`、`ATB_LLM_LCOC_ENABLE=0`。若需要「批大小与顺序无关」的确定性（同一 prompt 在任意 batch 下结果一致），用批不变性：`VLLM_BATCH_INVARIANT=1` 配合 `--no-enable-chunked-prefill --no-enable-prefix-caching --block-size 128`（`feature_guide/batch_invariance.md`），并先用官方 Quick Check 确认算子包可用：

```bash
python -c "import batch_invariant_ops, torch; op = torch.ops.batch_invariant_ops.npu_matmul_batch_invariant; print(op)"
```

**⑤ 性能对齐。** 用同一口径重测：仓库 `benchmarks/README.md` 的三组测试是给 PR 做回归用的固定口径——latency（输入 32、输出 128、batch 固定 8，看端到端均值/中位/p99）、throughput（ShareGPT 抽 200 条、batch 由 vLLM 自定、看吞吐）、serving（同样 200 条、平均 QPS 取 1 / 4 / 16 / inf，`inf` 表示同时到达，其余用固定种子泊松到达，看吞吐 + TTFT/ITL 的均值/中位/p99），在 Atlas 800I A2 上单模型约 800 秒；文档建议性能测试把 `load-format` 设为 `dummy`（随机权重、省下载时间）。你迁的是自己的业务负载，所以要**用你自己的长度分布**，但保留「固定种子、固定到达模型、固定最大长度、报告 p99、看 goodput」这几条同口径要求。别用峰值吞吐算成本，用达标的那部分（goodput），口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 精度对齐怎么做：一个可复算的口径

{{fig:ascend-migration-align|四层逐项加开关：BF16+eager → 图模式 → 量化 → PD 分离；每层只有一条判据和一个「先查什么」。}}

「一致」要定义成机器能算的东西。常用两个量：**共同前缀长度**（从第 0 个 token 起连续相同的个数）与**逐位一致率**（同位置相同 token 数 / 较长序列长度）。前者对首 token 分叉最敏感，后者适合看整体漂移；业务上再补一个抽样回归集（人工或规则判对错）覆盖「token 不同但语义等价」的情况。下面是一段演示口径的代码，数据是示意，不是实测：

```python
def agree(gpu, npu):
    """返回 (共同前缀长度, 逐位一致率, 一致 token 数, 基准长度, 对照长度)。"""
    length = max(len(gpu), len(npu))
    same = sum(a == b for a, b in zip(gpu, npu))
    prefix = 0
    for a, b in zip(gpu, npu):
        if a != b:
            break
        prefix += 1
    return prefix, same / length, same, len(gpu), len(npu)


# 示意数据：同一 prompt、贪心解码下的 token id 序列
cases = [
    ("BF16+eager", [11, 42, 7, 90, 3, 15], [11, 42, 7, 90, 3, 15]),
    ("+图模式", [11, 42, 7, 90, 3, 15], [11, 42, 7, 90, 3, 18]),
    ("+量化", [11, 42, 7, 90, 3, 15], [11, 42, 7, 88, 9, 2]),
]
for name, gpu, npu in cases:
    p, r, same, lg, ln = agree(gpu, npu)
    print(f"{name:10s} 共同前缀 {p}  token 一致 {same}/{max(lg, ln)}  = {r:5.1%}")
```

```output
BF16+eager 共同前缀 6  token 一致 6/6  = 100.0%
+图模式       共同前缀 5  token 一致 5/6  = 83.3%
+量化        共同前缀 3  token 一致 3/6  = 50.0%
```

读法：第一行（BF16 + eager）必须全同，否则先查权重、分词器、chat template 与提示词构造，而不是继续调参数；第二行图模式只允许「计算顺序不同带来的浮点级差异」，如果共同前缀直接掉到 0，要查图捕获输入（形状、mask、块表）是否与 eager 一致，以及是否开了 `TASK_QUEUE_ENABLE=2` 这类与图互斥的设置；第三行量化的差异是预期内的，判据换成业务集抽样一致率与困惑度，并准备退档（例如 W4A8 退回 W8A8）。**判据阈值由业务定，本页不给统一数字**；给的是「同一口径、每次只动一个开关」的流程。

## 不支持或实验性特性的替代方案

{{fig:ascend-migration-feature-map|特性对照：GPU 上常见的做法，在昇腾上换成什么；先看支持矩阵再决定是换实现、换参数还是先不上线。}}

`docs/source/user_guide/support_matrix/supported_features.md` 给出的状态分三档：🟢 Functional（可用并持续优化）、🔵 Experimental（接口与功能可能变）、🟡 Planned（计划中，部分有 PR/RFC）。`feature_matrix.md` 另列互斥特性，例如 ACLGraph `Full_Decode_Only` 与 `Piecewise` 互斥（❌），而异步调度、APC、chunked prefill、DP、EP、EPLB 等与两者都兼容（✅）。迁移时按下表做替代或降级：

| 特性 / 场景 | 昇腾状态（文档口径） | 替代做法或注意点 |
| --- | --- | --- |
| Encoder-Decoder 模型 | 🟡 Planned（还需 vLLM 先支持） | 迁移前先确认模型能不能换；别把上线时间押在这上面 |
| LoRA | 🔵 Experimental | 先验证多 LoRA 服务路径；业务只用一个 adapter 时可考虑合并进权重（常见做法，需自行验证精度） |
| Beam search | 🔵 Experimental | 先用贪心 / 采样上线；必须 beam 时灰度验证输出质量 |
| Pooling 类模型 | 🔵 Experimental | CI 需要适配更多模型；先选支持矩阵内的模型 |
| 投机解码 | 🟢 Functional（基础支持） | 配置写法参考仓库模板里的 `--speculative-config`；不同模型的接受率要实测 |
| Guided Decoding / 结构化输出 | 🟢 Functional | 可直接迁；仍需回归测试 |
| TP（含 TP>4 配图模式） / PP | 🟢 Functional | 图模式下的 TP>4 有专门说明，见 `graph_mode.md` |
| EP / EPLB | 🟢 Functional | 默认异步 EPLB 用昇腾 STAIR 策略；`eplb_config` 走 `--additional-config` |
| DP | 🟢 Functional | 支持 Qwen3 MoE 的 DP；多机 DP 见外部 DP launcher |
| PD 分离 | 🟢 Functional（含 xPyD） | KV 传输用 Mooncake / AscendStore 等连接器；跨机排错按 L0–L5 |
| 量化 | 🟢 Functional | W8A8、W4A8、W4A4/MXFP4 仅在验证过的模型+硬件组合上可用 |
| 图模式 | 🟢 Functional | ACLGraph（+ Npugraph_ex）为默认；XliteGraph 可选且需单独安装 |
| Context Parallel / CPU Binding | 🟢 Functional | PCP 需要 Model Runner V2 且模型支持所选组合 |
| KVPP / KV Pool / Runtime Guard / 细粒度 TP / KV cache CPU offload 等 | 🔵 Experimental | 别作为首版必选项；先在测试环境验证 |

从 GPU 角度还有几处「不是特性、但必须换」的对应关系：

- **集合通信**：NCCL → HCCL；确定性变量换成 `LCCL_DETERMINISTIC` / `HCCL_DETERMINISTIC` / `ATB_*`（FAQ 15）；多机要设 `HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`。
- **CUDA Graphs**：换成 ACLGraph（`torch.npu.NPUGraph`）；MLA 与图模式同开时 `num_heads / num_kv_heads` 需落在 {32, 64, 128}（FAQ 13），DeepSeek-V2-Lite 只有 16 头，文档说后续版本再支持。
- **注意力后端**：FlashInfer / FA3 不再存在；昇腾后端是 `attention_v1`（`ALWAYS` 支持图）、`mla_v1`、`sfa_v1` 与对应的 context parallel 变体（`UNIFORM_BATCH`），请求的整图模式可能被自动收窄（`graph_mode.md`）。中等并发下 FIA 可能不是最优，可按 FAQ 25 用 `pa_shape_list` 切到 PA。
- **Ray 选卡**：`--device-ids` 在 Ray 后端无效（只打印警告），改用 placement group 与各节点的 `ASCEND_RT_VISIBLE_DEVICES`（`device_selection.md`）。
- **KV 传输 / 跨机**：GPU 上的 NVIDIA 专有传输换成 Mooncake、AscendStore 与 HIXL/MemFabric 路线；排错分 L0–L5 六层（`kv_cache_pool_troubleshooting.md`）。
- **自定义插件里的 `torch.cuda.*`**：落到 `torch.npu` / `PrivateUse1`，机制见 [vllm-ascend 架构]({{base}}/project/llm-inference/vllm-ascend-arch/)。
- **vLLM 侧尚未支持的特性**：不在本仓库能力范围内，先查上游支持状态再规划。

## 量化权重的迁移路径

{{fig:ascend-migration-quant|先问「昇腾有没有对应内核」，再问「显存够不够」：有内核直接配参数加载，没有内核就用 ModelSlim 重新量化。}}

量化是迁移里返工最多的一步，因为它同时牵涉**格式、内核与精度**。把决策写成顺序：

1. **这份权重是谁产出的？** ModelSlim → `--quantization ascend`；LLM-Compressor → 不加 `--quantization`；原生 FP8 → 看 `fp8_mode`（默认 `mxfp8`，可选 `native`）。GPU 上其它框架（AWQ、GPTQ 等）本仓库量化指南未列入，按「没有对应内核」处理。
2. **硬件是哪一个？** Atlas 300I Duo 上 ModelSlim 不支持 W4A4 与 W4A8；W8A8 在 32B 级模型、显存吃紧的卡上是常见平衡点（FAQ 24 口径），W4A8/W4A4 最省但有精度代价。验证过的模型+硬件组合才标 Functional。
3. **显存够不够？** 够就先跑 BF16 基线；不够再量化，**量化后必须重跑精度对齐**（见上一节），并准备退档方案。
4. **量化工具怎么跑？** 官方量化指南给了 ModelSlim（推荐）与 LLM-Compressor 两套脚本，ModelSlim 支持多卡量化；具体调用参数以你安装的工具版本为准（本页不复制整段脚本，避免版本漂移）。

量化对性能的收益来自两头：权重字节变少（解码带宽受限时步时间变短）与 Cube 走 INT8/FP8 通路（算力受限时有利）；细节在 [昇腾量化]({{base}}/project/llm-inference/ascend-quant/)。**代价**是精度与内核覆盖的约束；**什么时候不该量化**：显存装得下、瓶颈在预填充或通信、或业务对数值极敏感时，先保持 BF16。

## 迁移验收清单（可直接当检查表用）

| 检查项 | 怎么查 | 通过判据 |
| --- | --- | --- |
| 版本带 | `python3 collect_env.py`、`versioning_policy.md` 整行对照 | vLLM / vllm-ascend / CANN / torch_npu / Python 全部落在一行内 |
| 设备与环境 | `npu-smi info`、插件激活日志、最小 import | 设备 Health OK；`Platform plugin ascend is activated` |
| 权重加载 | 启动日志与首条请求 | 权重格式与 `--quantization` / `fp8_mode` 匹配，无内核缺失报错 |
| 参数迁移 | 对照本页参数表与 `--additional-config` 键 | 无失效环境变量；块大小、后端、选卡方式已改写 |
| 精度对齐 | 贪心 + BF16 + eager 逐层加开关，共同前缀与业务集回归 | 每层判据达标；偏差定位到具体开关 |
| 确定性（按需） | FAQ 15 四个变量；或 `VLLM_BATCH_INVARIANT=1` 与配套开关 | 同 prompt 重复请求 token 序列一致 |
| 性能对齐 | 同长度分布、同到达模型、固定种子、看 p99 与 goodput | 达到验收页设定的 SLO；记录对比条件 |
| 容量与抢占 | 启动日志的 KV 容量两行、运行期 KV 占用与抢占计数 | 目标并发下不触顶、无显著抢占重算 |
| 回滚预案 | 镜像 tag 与基线版本已留档，最小验证可重跑 | 任一时刻可切回上一版本带 |

验收的指标定义与压测模型见[验收测试]({{base}}/project/inference-deployment/acceptance/)；灰度、触发回滚条件与变更记录见[上线与回滚]({{base}}/project/inference-deployment/rollout/)。

## 常见误区

1. **先调性能，后对齐精度。** 顺序反了会白做：精度偏差可能来自量化或图模式，先把 BF16 + eager 基线对齐，再逐项加开关。
2. **把 GPU 的量化权重直接复制过去。** 没先查「有没有对应内核」，结果启动报错或加载后错误输出；先定格式，再谈显存。
3. **块大小沿用 16/64。** 昇腾注意力后端只支持 128 的块大小，旧调优经验里的 KV 账本要按 128 重算。
4. **改了开关只看「启动没报错」。** 很多昇腾开关在 `--additional-config` 里写错键名只打 warning 就被丢弃；改完用输出对齐与日志确认真的生效。
5. **拿峰值吞吐对比性能。** 用同口径下的 goodput 与 p99，别用两个不同长度分布的数字下结论。
6. **把实验性特性当首版必选项。** LoRA、KVPP、KV Pool、Runtime Guard 等都标着 Experimental；先上 Functional 组合，再逐项验证。

四页读到这里，昇腾部署的「装、起、运维、迁」就闭环了。返回总览可以从[需求与约束]({{base}}/project/inference-deployment/deploy-planning/)重新核对目标，或直接进入[验收测试]({{base}}/project/inference-deployment/acceptance/)。
