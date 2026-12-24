---
title: 昇腾软硬件栈：达芬奇、CANN 与 torch_npu
summary: 昇腾与 CUDA 的差别不是「算子换了名字」，而是执行面的三层替换：达芬奇 AI Core 的 Cube/Vector 与缓冲层级、CANN 的算子库与图编译、torch_npu 的 PrivateUse1 运行时设施。vLLM 的调度、块表与 KV 账本原样保留，被换掉的都在执行面。
points:
  - 达芬奇架构：cube、vector 与内存层次
  - CANN、算子库与图编译在推理里的角色
  - torch_npu：PyTorch 怎样落到昇腾上
  - 与 GPU 栈的对应关系和差异
src: "[华为 AscendC 基本架构文档](https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html) · [vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend) · [vLLM 源码](https://github.com/vllm-project/vllm) · [vllm-ascend 版本策略](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/ascend-servers, llm-inference/memory-ledger, llm-inference/vllm-ascend-arch, inference-deployment/ascend-setup, inference-deployment/ascend-serve, llm-inference/ascend-attention, llm-inference/deepinfer-hardware]
tags: [昇腾, 达芬奇, AI Core, CANN, torch_npu, HCCL]
---

## 先把问题摆出来：一条命令搬过去，坏在哪

一份在 A100 上调好的 `vllm serve` 命令，原封不动贴到达芬奇卡上，会一路报错：没有 `libatb.so`、找不到 `npu-smi` 对应的设备、`torch.cuda` 全是空对象。这些报错看起来琐碎，但指向同一件事：**vLLM 的模型代码几乎没有 CUDA 依赖，真正依赖硬件的都在执行面**——矩阵乘落在哪个库、KV cache 用什么布局、算子怎么下发、卡间怎么做集合通信、显存怎么分配。

所以「昇腾上的推理」要先回答一个定位问题：从 vLLM 到芯片，这条路径上哪些层可以原样复用，哪些层必须重写。答案可以压成一张对照图。

{{fig:ascend-stack-layers|同一份 vLLM 压在两套栈上。左边四层右边四层一一对应：Python 层共用，算子库、内核、通信与图执行分别由 CANN 与 CUDA 承担。}}

记住这张图的读法：**越往上越通用，越往下越由硬件决定**。后面 6 页讲的 patch、量化、图模式、PD 传输，都是在这张图上找「哪一层被换了」。

## 达芬奇：一个 AI Core 里放三类计算单元

华为 AscendC 官方文档把 AI Core 拆成三部分：计算单元（Cube Unit、Vector Unit、Scalar Unit）、存储单元（L1 Buffer、L0A/L0B/L0C Buffer、Unified Buffer、BiasTable Buffer、FixPipe Buffer）、搬运单元（MTE1、MTE2、MTE3、FixPipe）。同一份文档还给出两种工作模式：**耦合模式**（Cube 与 Vector 共享一个 Scalar）与**分离模式**（AIC 只有 Cube、AIV 只有 Vector，各自带 Scalar，按 1:N 配对）。

{{fig:ascend-stack-aicore|一个 AI Core 的内部。Cube 吃规则矩阵，Vector 做逐元素与归约，MTE 在 HBM、L1、L0、UB 之间搬数据；HBM 带宽才是单步 decode 的主约束。}}

**它解决什么问题**：GEMM 想要的数据流是「大块、规则、一次进多个值」，逐元素算子（softmax、LayerNorm、RoPE）想要的却是「小段、频繁读写」；把两者塞进同一个缓冲层级，中间的搬运就省掉了。**怎么实现**：MTE2 把 HBM 的数据搬进 L1，MTE1 再送到 L0A/L0B，Cube 在 L0C 出累加结果，FixPipe 负责累加后的量化与搬出；Vector 侧则围绕 UB 做流水。**代价**：算子必须按这套层级写，矩阵要转成分形布局——这就是为什么 vllm-ascend 的权重加载流程里到处出现 `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)`（见 `vllm_ascend/quantization/nz.py` 的 `NzCastSpec`）。**什么时候不该用这个心智模型**：不要把它当成「GPU 加了几个 buffer」。在 GPU 上写融合算子是为了少几次 kernel launch；在昇腾上融合还多一层收益——少几次 UB 与 HBM 之间的搬运，代价是每个算子都要重新设计缓冲切分。

有两个数字常被引用但没有出现在这份架构文档里：Cube 的矩阵分块是 16×16×16（标量单位），UB 容量随代际变化。**这两条本次未核实到一手规格页，只当常见说法**；本页后面的账全部只用「带宽决定 decode 时间」这一条能从官方规格页读到的量。另外，Cube 与 Vector 的物理数量比、单核有几个 AI Core，都要按产品型号查，不要把 A2 的数套到 A3 或 950 上。

## CANN：不是「昇腾版 CUDA」，是五样东西的合称

把 CANN 说成「昇腾的 CUDA」会误导，因为它其实是若干层的合称，而 vllm-ascend 的代码里能一一找到落点：

| 层 | 干什么 | 在 vllm-ascend 里的痕迹 |
| --- | --- | --- |
| 算子（aclnn / AscendC） | 提供一个算子库，也允许自己写核 | `csrc/attention/`、`csrc/moe/` 大量 AscendC 内核；调用走 `torch_npu.npu_fused_infer_attention_score` |
| 图编译（GE）与 ATB | 图优化与 Transformer 加速算子库 | `_warm_up_atb()`（`vllm_ascend/worker/worker.py`）；`ATB_MATMUL_SHUFFLE_K_ENABLE` 出现在确定性配置里 |
| 集合通信（HCCL） | 卡间 all-reduce / all-gather / all-to-all | `get_device_communicator_cls()` → `NPUCommunicator`；`HCCL_*` 环境变量一串 |
| 点对点传输（ADXL/HIXL） | 卡与卡、HBM 与 host 的直接搬运 | Mooncake 的 Ascend Direct Transport 建在 ADXL 上，PD 分离的 KV 走这里 |
| 运行时与驱动（HDK） | 设备管理、流、内存、图捕获 | `torch.npu.graph`、`aclrtMemcpyBatchAsync`（`VLLM_ASCEND_ENABLE_BATCH_MEMCPY`） |

**它解决什么问题**：把硬件的差异收到一个稳定接口后面，让 PyTorch 只需要认识一个运行时。**怎么实现**：上层通过 torch_npu 调 aclnn 算子；需要特定融合路径时（注意力预处理、MoE grouped matmul、RMSNorm+量化）直接写 AscendC 内核并注册成自定义算子（`vllm_ascend/ops/register_custom_ops.py`）。**代价**：版本耦合很硬——`versioning_policy.md` 把 vLLM Ascend、vLLM、CANN、torch、torch_npu、Triton-Ascend 甚至 Mooncake 的版本钉在一行里（v0.35.0rc1 配 CANN 9.3.0、torch 2.13.0 / torch_npu 2.13.0）。**什么时候不该用这套分工**：如果你只需要跑一个已经适配好的模型，别去碰 AscendC；反过来，如果某个注意力或 MoE 路径在昇腾上明显慢，而 aclnn 里没有对应融合算子，那多半只能自己写核，这是仓库 `csrc/` 存在的理由。

还有一条工程约定值得知道：`vllm_ascend/AGENTS.md` 明确写了「优先用上游扩展点，patch 是最后手段」，并且新增配置项只能进 `--additional-config`、不允许新加环境变量。这不是风格洁癖，而是让「哪些差异是真的硬件决定」保持可审计——每条差异都得有出处。

## torch_npu：PyTorch 落到昇腾的那一层

vLLM 的平台抽象里，昇腾被登记为 `PlatformEnum.OOT`（out-of-tree）、`device_type = "npu"`，而最关键的字段是 `dispatch_key = "PrivateUse1"`（`vllm_ascend/platform.py`）。这个 `PrivateUse1` 就是 PyTorch 给第三方后端留的分发键：所有 `torch.xxx` 操作在新的 dispatch key 上执行，负责接单的是 torch_npu。

torch_npu 提供的远不只是「算子转发」，vLLM 用到的设施至少有四类，缺一类就会少一条优化路径：

- **设备与内存信息**：`torch.npu.mem_get_info`（`NPUPlatform.get_device_total_memory`）、`torch.npu.memory_stats`（profile 峰值）。
- **图捕获与图回放**：`torch.npu.NPUGraph`、`torch.npu.graph`、`torch.npu.ExternalEvent`、`torch.npu.graph_task_update_begin/end`——全在 `vllm_ascend/compilation/acl_graph.py` 里。
- **核心算子入口**：`npu_fused_infer_attention_score(_v2)`、`_npu_paged_attention`、`npu_fusion_attention`（`vllm_ascend/attention/attention_v1.py`）。
- **布局与格式**：`npu_format_cast` 转 FRACTAL_NZ、`get_physical_device_id`（`NPUPlatform.visible_device_id_to_physical_device_id`，解决容器里设备号重排）。

**一个高频陷阱**：在热路径上对设备张量调 `.item()`，会触发同步回传并阻塞异步调度——`vllm_ascend/AGENTS.md` 专门为此写了审查要求，建议把判断留在设备侧（`torch.argmax`、`torch.sum`）或把 host 等待挪出关键路径。这类坑和 GPU 上一样存在，但在昇腾上一次同步的代价往往被低估，因为大家只盯着算子。

## 走一遍：一次 decode 前向的每一步落在哪层

把上面的层号贴到具体算子上，就成了一张「谁负责哪一步」的清单。遇到「这一步为什么慢」时，先查它落在这张表的哪一行，再决定往哪个方向调：

- **Embedding、RMSNorm**：逐元素与归约，落在 Vector、读写 UB；算子来自 aclnn 或 AscendC（`vllm_ascend/ops/` 里的融合算子会把 RMSNorm 与量化拼成一次，省掉一次写回 HBM）。
- **QKV / O / MLP 投影**：规则矩阵乘，落在 Cube；权重要先转成分形布局（`npu_format_cast` 到 FRACTAL_NZ），INT8 / FP8 的窄精度通路也落在这一步。
- **RoPE 与 KV 写回**：计算是逐元素，难点在寻址——写回的地址由块表算出，所以它和块大小 128 直接相关，见[昇腾上的注意力]({{base}}/project/llm-inference/ascend-attention/)。
- **注意力本体**：一次融合调用 `torch_npu.npu_fused_infer_attention_score`，分页 K/V 的寻址与 mask 都在算子内部完成，不先把 KV gather 成连续张量。
- **采样**：采样本身是设备侧的 torch 算子，但选出的 token id 得拿回 host 才能组下一批，这一次 `.item()` 就是一次同步——也是 `vllm_ascend/AGENTS.md` 特意提醒别在热路径上多做的那种同步。
- **卡间部分**：TP 的 all-reduce 由 HCCL 承担，能否与计算重叠取决于有没有放在独立通信流上；这类空隙正是图模式与多流优化要吃掉的对象。

这张清单的价值在于把提问收敛成三选一：**搬运受限（MTE 与 HBM）、算力受限（Cube）、还是下发受限（host）**。三者的解法完全不同——分别是调布局与融合、换精度或加卡、上图和减同步；不先分类就动手，基本是在猜。**代价与时效性**：融合算子在合并、命名在改，所以引用时要落到具体文件，以 `vllm_ascend/attention/attention_v1.py`、`vllm_ascend/ops/` 与 `csrc/` 为准。

## 同一套账：带宽决定单步的最短时间

到这里可以把硬件数字接进「显存—时间」这本账了。decode 阶段每生成一个 token，批大小 1 时至少要读一遍全部权重；所以一步的最短时间下界是

$$t_{\min} \ge \frac{\text{权重字节}}{\text{HBM 带宽}}$$

拿三种昇腾服务器的官方带宽数字代进去（这些都是**规格页数字，不是本页实测**）：

{{fig:ascend-stack-bandwidth|同一个 7B 模型，读一遍权重的时间随 HBM 带宽线性下降：0.8 TB/s 要 18.8 ms，4.0 TB/s 只要 3.8 ms——这就是「换一代卡换一代并发」的物理来源。}}

```python
GIB = 1024 ** 3
weights = 14 * GIB  # 7B 模型 FP16 权重，14 GiB ≈ 15.0 GB
rows = [("Atlas 800I A2 (32GB)", 0.8), ("Atlas 800I A2 (64GB)", 1.6),
        ("Atlas 800I A3", 3.2), ("Atlas 650E (950DT)", 4.0)]
for name, bw in rows:
    t_ms = weights / (bw * 1e12) * 1e3
    print(f"{name:22s} 带宽 {bw:4.1f} TB/s → 读一遍权重 {t_ms:5.1f} ms")
```

```output
Atlas 800I A2 (32GB)   带宽  0.8 TB/s → 读一遍权重  18.8 ms
Atlas 800I A2 (64GB)   带宽  1.6 TB/s → 读一遍权重   9.4 ms
Atlas 800I A3          带宽  3.2 TB/s → 读一遍权重   4.7 ms
Atlas 650E (950DT)     带宽  4.0 TB/s → 读一遍权重   3.8 ms
```

读法有三条：第一，批大小 1 的解码几乎完全由这一项决定，加卡做 TP 之所以能加速 decode，本质是把权重按卡切开、每张卡读的字节变少；第二，**prefill 受的是算力约束而不是带宽**，所以同一张卡上「预填充快、解码慢」是很常见的组合；第三，量化（W8A8 / W4A8）之所以在昇腾上也值得做，是因为它同时压小这个分子（权重字节）与让 Cube 的 INT8/FP8 通路跑起来。细节在[昇腾量化]({{base}}/project/llm-inference/ascend-quant/)一页。

## 迭代改进点：从「改 torch」到「硬件插件」

这条栈的演进有一个清晰的方向，值得单独点出来：

- **早期**：vllm-ascend 以「替换上游类、打 monkey patch」为主，与 vLLM 版本贴得很紧，每次上游重构都要跟着改。
- **现在**：按照硬件可插拔 RFC（#11162，`docs/source/index.md` 明确引用）走平台插件：`register()` 返回平台类名，上游通过 `vllm.platform_plugins` 入口点加载；`PyTorch` 侧走 `PrivateUse1`；需要跨过上游接口的地方才进 `vllm_ascend/patch/`，而且每条 patch 都写明 Target / Why / How / Related PR / Future Plan（见 `vllm_ascend/patch/__init__.py`，那里甚至写明了「将来某个上游 hook 出现后删除某 patch」）。
- **再往前一步**：把能力判断从「猜型号」变成「问能力位」。`vllm_ascend/device/hardware_profile.py` 的注释写得很直白：业务代码选能力（`HardwareCapability`），不要 branch 在 「A2 / A3 / A5」 字符串上。这是为了应付型号越来越多（910B、910C、310P、950、960）而做的抽象，也让「这个特性为什么在这张卡上不支持」有据可查。

## 常见误区

1. **「昇腾就是换套算子」**——真正要换的是执行面四件事：算子入口、内存布局、图执行方式、集合通信库。换完以后调度与 KV 账本仍然照旧。
2. **「CANN 的算子库能用就够了」**——vllm-ascend 内含大量 AscendC 内核（`csrc/attention/`、`csrc/moe/` 等），因为融合路径不在 aclnn 的覆盖范围内。
3. **「算力大就能跑得快」**——decode 看带宽、prefill 看算力，这两个瓶颈的解法完全不同。
4. **「图模式开着总比不开好」**——捕获占显存与启动时间，形状不命中的批会退回 eager；细节在[图模式与显存管理]({{base}}/project/llm-inference/ascend-graph/)。

下一步：既然栈已经看清楚，就可以问第一个工程问题——**vllm-ascend 到底替换了 vLLM 的哪些部件、又是怎么挂上去的**。[架构与适配层]({{base}}/project/llm-inference/vllm-ascend-arch/)接着讲插件注册与 patch 的落点。
