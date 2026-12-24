---
title: 硬件参数怎样映射到推理指标
summary: 四个硬件参数各管一个指标：显存容量决定并发上限，带宽决定解码速度，算力决定预填充速度，互联决定并行之后还能不能变快。把四条映射写成公式，就能拿着规格书反推服务能力。
points:
  - 显存容量与并发上限
  - 带宽与解码速度
  - 算力与预填充速度
  - 互联与并行效率
src: "[NVIDIA H100 产品页](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA H200 产品页](https://www.nvidia.com/en-us/data-center/h200/) · [NVIDIA DGX B200 产品页](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [NCCL 用户指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) · [vLLM 指标源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py)"
verified: 2026-12-23
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/memory-ledger, llm-inference/roofline, ai-servers/procurement, ai-servers/sizing]
tags: [roofline, 显存, 带宽, 算力, NVLink, TP]
---

## 一张规格书，四个数字各管什么

拿一块 H100 SXM 的规格：80 GB 显存、3.35 TB/s 带宽、989 TFLOPS FP16 稠密算力、NVLink 4 双向 900 GB/s。它们被拿去除以价格得到一个比值就能选型了吗？不行——**四个数字各自管一个不同的推理指标，而你账户能开多少并发、单请求多快、预填充多久，分别被不同的数字卡住。**

{{fig:hw-to-inference-map|四个硬件参数到四个推理指标的箭头，每条箭头上写着它的主导公式。容量管「能不能」，带宽与算力管「多快」，互联管「加卡还能不能变快」。}}

下面逐一拆开。每一节的结构都一样：公式 → 代入 → 在什么情况下失效。

## 显存容量 → 并发上限

并发上限不是由模型大小决定的，而是由「显存扣除固定项之后还能装多少 KV」决定的：

$$\text{并发上限} = \left\lfloor \frac{\text{显存} \times u - W - A - R}{\text{KV}_{\text{每请求}}} \right\rfloor$$

其中 $u$ 是显存利用率（引擎的 `gpu_memory_utilization`），$W$ 是权重，$A$ 是激活与临时缓冲，$R$ 是预留，$\text{KV}_{\text{每请求}}$ 就是显存账本里那个数。

{{fig:hw-to-inference-concurrency|同一模型（8B，fp16 权重 15 GiB，每请求 4096 token 的 KV 为 0.5 GiB）在三张不同显存的卡上能开多少并发。容量翻倍，并发也差不多翻倍。}}

三个容易忽略的点：

- **容量是硬门槛，不是线性收益。** 一个 70B 权重（fp8 下 70 GB）放在 80 GB 卡上，72 GB 可用里装下 70 GB 权重后连激活都放不下——并发是 0，不是「少一点」。这就是为什么「显存够不够」的答案只能是一个整数。
- **每请求 KV 随上下文变。** 从 4k 到 32k，并发直接掉到四分之一到八分之一；GQA 与 MLA 的价值就体现在这一项。
- **权重精度省的是固定项。** 从 fp16 改 fp8 权重，权重从 15 GiB 降到 8 GiB，80 GB 卡的并发从 108 涨到 122，只多 13%；同样省 7 GiB 若能用在 KV 量化上，收益也差不多——真正大幅提高并发要靠 MLA 或缩上下文。

## 带宽 → 解码速度

解码每步只算一个 token（批大小 1），但要把全部权重读一遍，因此它不是算力受限而是带宽受限。这一条是 [Roofline]({{base}}/project/llm-inference/roofline/) 在推理里最直接的应用：

$$t_{\text{步}} \approx \frac{\text{权重字肂} + \text{该批 KV 字节}}{\text{带宽} \times \text{MBU}}, \qquad \text{t/s}_{\text{单请求}} = \frac{1}{t_{\text{步}}}$$

MBU（内存带宽利用率）是评估值，实测常在 0.4–0.7 之间，上页与下面算例取 0.5。

{{fig:hw-to-inference-decode|同一张 H100（3.35 TB/s，效率 50%），不同参数量在批大小 1 时的解码速度理论上限。权重越大，每步要读的字节越多，t/s 越低；这是下界，不是悲观估计。}}

从公式里直接能读出三条推论：

1. **解码的 t/s 与参数量成反比。** 405B 的单流 t/s 只有个位数，这就是为什么大模型需要多卡 TP 把权重分开（每张卡只读自己那 1/TP），或者靠 MTP/DFlash 这类投机解码每步多吐几个 token。
2. **批处理能摊薄权重，但摊不薄 KV。** 批 8 时每步读「1 份权重 + 8 份 KV」，总吞吐上升，单请求变慢；这是吞吐与延迟的基本 trade-off，也是容量规划里「并发」与「TPOT」两个约束的来源。
3. **KV 读到后期会很重。** 8B 模型在 32k 上下文下，每请求 KV 约 4 GiB，单请求解码时 KV 已占每次读取量的 1/5；批 32 时 KV 超过权重，公式的分子从「权重主导」切成「KV 主导」。此时反而变成算力与带宽混合受限，想提速要说面更宽的带宽或压缩 KV。

## 算力 → 预填充速度

预填充一次处理 N 个 token，每个参数每个 token 做一次乘加，大约两次浮点运算，所以：

$$\text{FLOPs}_{\text{prefill}} \approx 2 \cdot N \cdot P, \qquad \text{TTFT}_{\text{prefill}} = \frac{2 N P}{F_{\text{峰值}} \times \text{MFU}}$$

{{fig:hw-to-inference-prefill|H100（FP16 稠密 989 TFLOPS，MFU 40%）上四个组合的预填充时间：提示词长度翻 4 倍、参数量接 9 倍，时间就翻 35 倍。}}

要注意两件事：

- **MFU 不是常数。** 它随批大小、序列长度、内核质量变化。长序列、大 matmul 时接近 0.5—0.6，短序列或小矩阵时能掉到 0.2 以下。所以「算力越大预填充越快」的方向对，但比例不一定线性。
- **长上下文会跑出 $2NP$ 这个公式。** 上面的式子只算线性部分；attention 自身还有与 $N^2$ 成正比的项（每层 $\propto N^2 d$）。4k 时它可忽略，32k、128k 时它开始超过线性项，否则会低估长提示词的 TTFT。

## 互联 → 并行效率

当单卡装不下模型或单卡吞吐不够时，就把模型拆到多张卡上。拆开之后每层都会多一次通信：张量并行（TP）每层要做两次 all-reduce，通信量约：

$$\text{Vol}_{\text{每层}} \approx 2 \cdot \frac{TP-1}{TP} \cdot (B \cdot S \cdot h) \cdot 2\ \text{字节}$$

其中 $B \cdot S$ 是这一批要处理的 token 数，$h$ 是隐藏维，最后那个 2 是 fp16 两字节。把每层加起来再除带宽，就是每一步在通信上等的时间。

{{fig:hw-to-inference-interconnect|同样一份 all-reduce 数据，换一根链路要等多久（相对耗时 = 带宽的反比）。机内 NVLink 与机间 IB 差 9 倍，与普通以太差 18 倍。}}

三条推论：

1. **TP 要留在 NVLink 域内。** 机内一步 all-reduce 只需零点几毫秒，跨机就变成几毫秒，而每层都要做——累积起来直接把 TPOT 顶穿。这是「跨机只用小通信量的并行方式」的根本原因。
2. **PP、EP、DP 的通信量小得多。** 流水线并行（PP）只在阶段边界传 activation，且能与计算重叠；数据并行（DP）只在梯度同步或 KV 共享时通信；专家并行（EP）的 all-to-all 量大但可以按需调度。拓扑与并行的配合在互联组里展开。
3. **批大小是把双刃剑。** 批越大，all-reduce 的 token 数 $B \cdot S$ 越多，通信量线性增长；但计算量也同步增长，所以通信占比在理想情况下不变，真实中会因拥塞而恶化。

## 把四个映射写成代码

下面这段直接把四个公式写成函数，可以改成自己的模型与卡：

```python
def concurrency(gb, weight_gb, act_gb=3.0, util=0.9, kv_gb=0.5):
    pool = gb * util - weight_gb - act_gb
    return max(0, int(pool // kv_gb)) if pool > 0 else 0

def decode_tps(bw_tbs, weight_gb, kv_gb=0.5, mbu=0.5):
    return bw_tbs * 1e12 * mbu / ((weight_gb + kv_gb) * 1024**3)

def prefill_ms(n, params, tflops, mfu=0.4):
    return 2 * n * params / (tflops * 1e12 * mfu) * 1000

def tp_comm_ms(tp, batch, layers, hidden, bw_gbs):
    vol = layers * 2 * (tp - 1) / tp * batch * hidden * 2
    return vol / (bw_gbs * 1e9) * 1000

for name, gb, bw, tf in (("H100 80GB", 80, 3.35, 989), ("H200 141GB", 141, 4.8, 989)):
    print(f"--- {name}")
    print(f"  8B fp16: 并发 {concurrency(gb, 15)}，解码 {decode_tps(bw, 15):.0f} t/s，预填充 2k {prefill_ms(2048, 8e9, tf):.0f} ms")
    c70 = concurrency(gb, 70, 4.0)          # 70B 按 fp8 权重（70 GB）算
    if c70:
        print(f"  70B fp8: 并发 {c70}，解码 {decode_tps(bw, 70):.1f} t/s，预填充 2k {prefill_ms(2048, 70e9, tf):.0f} ms")
    else:
        print("  70B fp8: 装不下（权重 70 GB + 激活 4 GB 超过 72 GiB 可用显存），并发 0")
print("TP=8 每步 all-reduce（70B，批 64，80 层，hidden 8192）:")
print(f"  NVLink 450 GB/s : {tp_comm_ms(8, 64, 80, 8192, 450):.2f} ms")
print(f"  IB 400G 50 GB/s : {tp_comm_ms(8, 64, 80, 8192, 50):.2f} ms")
```

```output
--- H100 80GB
  8B fp16: 并发 108，解码 101 t/s，预填充 2k 83 ms
  70B fp8: 装不下（权重 70 GB + 激活 4 GB 超过 72 GiB 可用显存），并发 0
--- H200 141GB
  8B fp16: 并发 217，解码 144 t/s，预填充 2k 83 ms
  70B fp8: 并发 105，解码 31.7 t/s，预填充 2k 725 ms
TP=8 每步 all-reduce（70B，批 64，80 层，hidden 8192）:
  NVLink 450 GB/s : 0.33 ms
  IB 400G 50 GB/s : 2.94 ms
```

输出里最值得看的是两个对比：H100 与 H200 的 70B 那一行（前者直接装不下，后者能开一百多并发），以及 TP=8 每步通信在 NVLink（0.33 ms）与 IB（2.94 ms）上差近 9 倍（实际跨机时还会加上入口延迟与拥塞）。

## 哪些时候这四个映射会失真

- **MoE 模型**：每 token 只激活部分专家，权重读取量不等于「参数量 × 字节」，解码速度更高，但也因此更吃互联（all-to-all）与显存容量（全专家得装下）。
- **长上下文**：attention 的 $N^2$ 项与 KV 读取量同时上升，预填充与解码都偏离简单线性。
- **PD 分离**：预填充节点与解码节点是两套不同的硬件配置，不能拿同一个「单卡能力」去算两边。
- **批大小很小与很大两端**：摊大到很小的时候，每步固定开销（内核启动、调度）占比高；太大时 KV 读取超过权重，带宽预算要从「权重主导」切到混合。
- **多租户与 MIG**：切片后算力与带宽都是台阶式分割，不适用连续公式。

## 汇总：哪个指标看哪个参数

| 推理指标 | 主导硬件参数 | 公式口诀 | 调什么最快 |
| --- | --- | --- | --- |
| 并发上限 | 显存容量 | KV 池 ÷ 每请求 KV | 缩上下文、KV 量化、MLA |
| 解码 t/s（单流） | 带宽 | 带宽 ÷ 每步读字节 | 减权重（量化/TP）、投机解码 |
| 预填充 TTFT | 算力 | 2NP ÷ (峰值×MFU) | 分块预填充、前缀缓存 |
| 跨卡效率 | 互联带宽 | 通信量 ÷ 带宽 | TP 困在机内、换小通信量并行 |

## 接下一页

四个公式都有了，下一步是把它们拧成一件事：给定目标 QPS 与延迟，反推出要买多少张卡。[容量规划]({{base}}/project/ai-servers/sizing/) 给出一个从目标到卡数的完整算例。
