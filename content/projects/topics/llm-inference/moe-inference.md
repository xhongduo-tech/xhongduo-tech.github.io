---
title: MoE 推理：路由、专家并行与负载均衡
summary: 稀疏激活把「容量」和「每 token 计算量」解耦：DeepSeek-V3 有 671B 总参数却只算 37B，但解码每步读的权重并没有同比变少，算术强度只有同激活量稠密模型的 5.5%。于是 MoE 推理的主线是三件事：top-k 路由与共享专家、EP 的两次 all-to-all、EPLB 用冗余副本把长尾负载摊平。
points:
  - 稀疏激活怎样改变算术强度
  - 专家并行与 all-to-all
  - 负载不均与专家复制
src: "[Switch Transformer](https://arxiv.org/abs/2101.03961) · [GShard](https://arxiv.org/abs/2006.16668) · [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) · [DeepSeek EPLB 开源实现](https://github.com/deepseek-ai/eplb) · [vLLM 并行配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py) · [vLLM EPLB 默认策略](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/eplb/policy/default.py)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/parallel-comm, llm-inference/parallelism, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/mla-dsa, llm-inference/deepinfer-model]
tags: [MoE, 专家并行, EP, EPLB, all-to-all, 负载均衡]
---

## 671B 的模型，为什么不能按 37B 的速度跑

DeepSeek-V3 的技术报告开篇给了两个数：671B 总参数，每 token 激活 37B（[技术报告](https://arxiv.org/abs/2412.19437) 摘要）。字面理解，每生成一个 token 只算 37B 参数，运行成本应该接近一个 37B 稠密模型。实际不是——把这两个数放进 Roofline 的账本里，会看到**稀疏激活省掉的是计算量，不是权重读取量**：批一大，每层的 256 个路由专家几乎都会被摸到，解码每步仍要把全部权重从显存里读一遍（FP8 下 671 GB）。

这一页沿着这笔账往下推：稀疏激活改了哪几项、EP 的两次 all-to-all 要花多少、专家负载为什么必然不均、EPLB 的复制与迁移又改了哪一项。并行度怎么切、EP 组怎么配，[分布式并行]({{base}}/project/llm-inference/parallelism/) 已经讲过；这里讲底层的账本与条件。

{{fig:moe-inference-layer|一个 MoE 层的数据流：router 选 top-8、dispatch 把 token 送到专家所在卡、算完 combine 收回、再与共享专家相加。图下几行是 DeepSeek-V3 的部署数字与 vLLM 的 all2all 后端名字。}}

## 先看模型本身：路由从 top-1 走到 top-8 加共享专家

MoE 层用「路由 + 一组专家 FFN」替换单个 FFN。最早的规模版本（Shazeer 等人 2017，带噪声的 top-k 门控，[arXiv 1701.06538](https://arxiv.org/abs/1701.06538)）让每个 token 去多个专家；GShard 用 top-2，并引入**容量因子**与负载辅助损失；Switch Transformer 把路由简化成 **top-1**，理由是每个 token 只去一个专家时专家批大小可以更大、路由计算更省、通信更简单。代价是：每个专家只接收 $(\text{总 token 数} / \text{专家数}) \times \text{capacity\_factor}$ 个 token，超出的 token 在这一层**被丢弃**（不计算，靠残差绕过）——Switch 论文图 3 画的就是溢出；它同时补了三项稳定性改进：路由在 fp32 里算（selective precision，在 all-to-all 之前转回 bf16，不让 fp32 张量进网络）、权重初始化缩到 0.1 倍、专家 FFN 的 dropout 提到 0.4。Switch-Base 用 7B 参数、与 T5-Base 相同的每序列 FLOPs（124B），换来最高 7 倍预训练速度；Switch-C 做到 1571B 参数、2048 个专家、890B FLOPs/序列（[arXiv 2101.03961](https://arxiv.org/abs/2101.03961) 表 1、表 9 与第 2 节）。

DeepSeek-V3 走的是另一条迭代路线（报告第 2.1 节与第 4.2 节）：

| 设计点 | Switch Transformer | DeepSeek-V3 |
| --- | --- | --- |
| 路由 | top-1，softmax | 256 选 8，sigmoid 亲和度 |
| 专家规格 | 少量大专家（最多 2048 个） | 大量细粒度专家（中间维 2048）+ 1 个共享专家 |
| 负载平衡 | 辅助损失，α=1e-2 | 无辅助损失：选择时加偏置 b，γ=0.001 调前 14.3T token；另有序列级辅助损失 α=1e-4 |
| 溢出处理 | 超容量丢弃 token | 不丢 token；每 token 最多发往 4 个节点 |
| 部署 | 专家并行 + 数据并行 | 预填充 EP32、解码 EP320，加冗余专家 |

这张表里三个变化各对应一个问题：

1. **top-1 → top-8**：单专家表达能力与泛化受限；top-8 把「选哪个专家」变成「选哪 8 个」，路由容量上去了，但每个 token 的通信目的地从 1 个变成 8 个。
2. **辅助损失 → 无辅助损失偏置**：辅助损失在训练里压负载，但会干扰主目标；V3 给每个专家一个可调偏置 $b_i$，只参与 top-k 的选择（门控权重仍用原始亲和度），每步按负载把 $b_i$ 加或减 $\gamma$。推理时这个机制不产生额外计算，它留下的是训练出来的路由分布。
3. **不丢 token + 节点受限路由**：不再让容量限制软件，而是用统计信息选哪些专家要被复制，再用「每 token 最多 4 个目的节点」（$M=4$）压住跨机流量。

## 稀疏激活怎样改变算术强度

[Roofline]({{base}}/project/llm-inference/roofline/) 页给过稠密模型的公式：解码一步读 $P\cdot b$ 字节权重、算 $2PB$ FLOP，算术强度 $\mathrm{AI} = 2B/b$（bf16 时 $b=2$，所以 $\mathrm{AI}=B$）。MoE 改的是分母里的总参数 $P$ 和分子里的激活量：

$$\mathrm{AI}_{\text{MoE}} = \frac{2 B \cdot P_{\text{act}}}{P_{\text{total}} \cdot b} = \frac{P_{\text{act}}}{P_{\text{total}}}\cdot \frac{2B}{b}$$

把 DeepSeek-V3 的数代进去：$P_{\text{act}}/P_{\text{total}} = 37/671 \approx 5.5\%$，bf16 下 $\mathrm{AI}_{\text{MoE}} \approx 0.055\,B$。H100 SXM 的 bf16 拐点是 $989\ \mathrm{TFLOPS} / 3.35\ \mathrm{TB/s} \approx 295$ FLOP/byte，于是：

- 稠密 37B 模型：$B \ge 295$ 个 token 就能跨过拐点；
- MoE（671B/37B）：要 $B \ge 295 / 0.055 \approx 5{,}400$ 个 token 才能跨过拐点。

{{fig:moe-inference-intensity|两条线：稠密 37B 的强度等于批大小，MoE 的强度是批大小的 5.5%。拐点线横穿了很远才被 MoE 线碰到——中间那一大片区域里，MoE 一直待在带宽受限的半边。}}

### 「读全量权重」这个假设什么时候成立

上面那笔账假设批足够大、256 个路由专家都被摸到。批很小时，只有被选中的那 8 个专家需要读权重。按「每层 256 个专家里等概率选 8 个」的粗略模型，批 $B$ 个 token 摸到的专家数约为

$$E_{\text{touched}} \approx 256\left(1 - (1 - 8/256)^{B}\right)$$

$B=1$ 时是 8 个（3.1%），$B=16$ 时约 102 个（40%），$B=64$ 时约 222 个（87%）。换句话说，**「单 token 只读 37B 权重」只在步上很空的时候成立**；只要步上有几十个 token，权重流量就回到了 671B 量级，只是每个专家要算的 token 变多了。这解释了两件事：

- 为什么 MoE 的延迟对批极其敏感：单条流和小批时它像个 37B 模型，批一上来立刻显出 671B 的权重代价；
- 为什么 MoE 必须配大 EP：671 GB 权重摊到 320 张卡是每卡 2.1 GB；单张卡读一遍 671 GB 要 200 ms，EP=320 每卡只要 0.63 ms。EP 本质上是拿卡数换每卡的权重容量与带宽。

## 专家并行与 all-to-all

### 路由、dispatch、combine 三个动作

开启 `--enable-expert-parallel`（`vllm/config/parallel.py:330`，默认 `False`）后，MoE 层的专家权重按 EP 组切分；专家层不再像稠密层那样在 TP 组里做 all-reduce，而是四步：

1. **route**：每个 token 算亲和度、取 top-k，得到逻辑专家编号与权重；
2. **dispatch**：每个 rank 把 token 的隐藏向量发给「持有它要的专家的那些 rank」——一次 all-to-all；
3. **compute**：每个 rank 用本地专家算 FFN；
4. **combine**：把结果按原路送回，再按 top-k 权重相加。

每 token 每层发两次：dispatch 发隐藏向量（hidden 7168、bf16 每份 14336 B），top-8 就是 $8 \times 14336 = 112$ KiB；combine 再把 8 个专家输出发回，量相同。DeepSeek-V3 有 58 个 MoE 层，单个 token 走完一遍模型约 13 MB 的专家通信。这是 EP 的固定成本，跟批大小无关。

`vllm/distributed/device_communicators/all2all.py` 里的几种后端，就是在「怎么把这一步做得更快」上做文章：

| 后端 | 做法 | 适用 |
| --- | --- | --- |
| `allgather_reducescatter` | 用 all-gather 收齐所有 token，算完用 reduce-scatter 收回 | 通用兜底；`auto` 的默认之一 |
| `alltoall_batched` | 真正的点对点交换，只发给持有目标专家的 rank | 通用、消息较小 |
| `deepep_high_throughput` / `deepep_low_latency` | DeepEP 的 HT / LL 内核（后者带低时延查询掩码缓冲） | 预填充 / 解码分开选型 |
| `flashinfer_nvlink_two_sided` / `one_sided` | NVLink 域内的 all2all 内核 | 单节点、NVLink 全互联 |
| `nixl_ep` / `moonep` / `mori` / `mooncake_ep` | 各自的 EP 通信实现（NIXL、MoE 专用内核、MoRI） | 平台相关 |

`allgather_reducescatter` 不是「错的」选择：它每卡的数据量与环上的 all-to-all 相同（都是 $(N-1)/N \cdot S$ 一趟，见 [并行与通信]({{base}}/project/llm-inference/parallel-comm/)），但两个集合操作各自要一次全局同步，还会把「每个 token 去哪些专家」的稀疏性抹平；好处是只依赖通用集合通信，跨机也能跑。DeepEP 的 LL 内核则专为解码的小批、低时延优化——这正是 DeepSeek-V3 解码单元「每卡 1 个专家、IB 直接点对点 + IBGDA」那条路线在 vLLM 里的对应物。

### 部署形态：EP 不是孤立开着的

DeepSeek-V3 报告的部署（第 3.4 节）把「切什么」写得非常具体：

- **预填充**最小单元 4 节点 32 GPU：注意力 TP4 + 序列并行、DP8；MoE 用 EP32，每卡 8 个专家；另有 32 个冗余专家，每卡变成 8+1；浅层稠密 MLP 用 TP1 省 TP 通信。为把 all-to-all 与 TP 通信藏起来，预填充同时处理两个微批——一个微批的注意力 / MoE 去盖另一个微批的 dispatch / combine。
- **解码**最小单元 40 节点 320 GPU：注意力 TP4+SP、DP80，MoE 用 EP320——每卡只放 1 个专家，另 64 卡放冗余专家与共享专家；dispatch / combine 走 IB 直接点对点，用 IBGDA 压低时延。

和[并行]({{base}}/project/llm-inference/parallelism/)那页的「DBO 微批门槛、EP 组 = DP×PCP×TP」放在一起看，规律很清楚：**预填充**每步 token 多、通信可以靠微批重叠藏起来，EP 不必开到最大；**解码**每步 token 少、延迟敏感，所以把 EP 开到极大，用更多卡摊权重带宽、单专家独占一张卡，并配低时延内核。

### 代价与边界

- **不开 EP，用 TP 切专家也可以**（vLLM 默认让专家层成 `DP×TP` 的张量并行组）。代价是每层要做 all-reduce，专家权重切得越细越吃通信；EP 把「每层两次 all-reduce」换成「每层两次 all-to-all」，哪个划算要看 EP 组的大小与通信后端。
- **EP 需要所有 rank 每步一起走**。没有请求的 rank 也要跑 dummy batch，否则 all-to-all 等不齐（DP 补齐逻辑见并行页的 `sync_cudagraph_and_dp_padding`）。所以 EP 组越大，padding 浪费与负载不均的后果越重——这正是下一节的主题。

## 负载不均与专家复制

### 不均从哪来

两处来源叠加：

1. **路由本身长尾**：router 是训练出来的函数，不同专家的命中频率天然有差异；共享专家还被特意设计成每层必算的重载专家。
2. **静态放置把负载固化在卡上**：默认 `linear` 放置是连续切分（4 个专家、2 张卡时卡 0 拿 [0,1]），某张卡拿到的专家整体偏热，它每步都比别人慢。`round_robin` 放置（`expert_placement_strategy`，`config/parallel.py`）能缓解分组专家的偏斜，但解决不了单个专家过热。

EP 一步的时间由最忙的槽位决定，不是平均值。4 张卡负载 `10 / 9 / 5 / 3` 时平均利用率只有 $6.75/10 = 68\%$；重排到 `7 / 7 / 7 / 6` 才到 96%。

{{fig:moe-inference-imbalance|左边是重排前的 4 张卡，最高那根柱子决定步长；右边是把热专家复制成多份、按卡摊开之后。平均值没变，变的是最大值的下降。}}

### 核心数据结构：phy2log

EPLB（DeepSeek 开源的专家并行负载均衡器，vLLM 的实现注明「adapted from DeepSeek EPLB」）不改模型本身，只维护一张映射：**物理槽位 → 逻辑专家**（`phy2log`，`vllm/distributed/eplb/`）。每个物理槽位占一份专家权重，多个槽位可指向同一逻辑专家（这就是冗余专家）。路由时先用逻辑 id 算 top-k，再查表换成物理槽位发出去；专家算的是同一份权重，所以**语义完全不变**，变的只是「哪个槽位来做」。

vLLM 的实现分三步（`vllm/distributed/eplb/policy/default.py`）：

1. **`replicate_experts`**：把 $N_{\text{phy}} - N_{\text{log}}$ 个冗余槽位逐个分给当前最该被复制的专家——依据 `argmax(weight / logcnt)`，即按已有副本数摊平后单副本负载最大者；
2. **`balanced_packing`**：各组按权重降序排序，依次放进当前最轻的「包」，每包固定 $n/m$ 个对象；
3. **`rebalance_experts_hierarchical`**：考虑节点间带宽更慢，先按节点打包、再在节点内按 GPU 打包，并尽量保持层内已有位置（`preserve_intragpu_slots`）以减少搬运。

{{fig:moe-inference-eplb|EPLB 的闭环：每步在 GPU 上记录各专家命中数（窗口 1000 步），到 3000 步时策略算出新映射；只有被移动的专家需要搬权重，路由只需查表。}}

### 配置、异步与「什么时候不该开」

`EPLBConfig`（`vllm/config/parallel.py:178`）的关键默认值：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `window_size` | 1000 | 统计负载的步数窗口 |
| `step_interval` | 3000 | 触发重排的步间隔；比窗口大时只用最近一个窗口 |
| `num_redundant_experts` | 自动 | 不指定时取合法最小值并向上取整到 EP 的倍数 |
| `use_async` | True | 策略在独立 CPU 子进程里算，不阻塞前向 |
| `policy` | None → `default` | 另有 `lpt_2d`：decode 步与带 prefill 的步分开平衡，接近平衡时每次只挪少量副本 |
| `log_balancedness` | False | 开它会带来通信开销，只在排障时开 |

再往外，`enable_eplb` 默认 `False`（`config/parallel.py:347`），且要求 `enable_expert_parallel=True`，否则启动时报错。DeepSeek-V3 的生产做法是「依据线上统计、定期（例如每 10 分钟）调整冗余专家集合，再在节点内按观察到的负载重排专家」——周期重排是常规运维动作，不是特例。

什么时候不该开：

- **路由本身很均匀**（或层数少、专家少）：重排的权重搬运比收益贵；
- **显存很紧**：冗余专家占额外权重（DeepSeek-V3 单个专家 3 张 7168×2048 矩阵，约 44M 参数，FP8 下约 44 MB）；
- **负载抖动比重排周期更快**：3000 步一次追不上突发，反而制造搬运抖动；这时优先考虑打散放置（`round_robin`）或扩大 EP。

## 把数算一遍

下面把本页四个数字一次算出来：参数账、算术强度、专家命中数、带宽账。超参取自 DeepSeek-V3 报告：61 层、hidden 7168、前 3 层稠密、每个 MoE 层 256 路由专家 + 1 共享专家、专家中间维 2048、top-8。

```python
hidden, inter, moe_layers, n_layers = 7168, 2048, 58, 61
per_expert = 3 * hidden * inter            # SwiGLU 的 gate / up / down 三张矩阵
routed = per_expert * 256 * moe_layers
shared = per_expert * moe_layers
act_routed = 8 * per_expert * moe_layers
mla = n_layers * (hidden * 1536 + 1536 * 128 * 128 + hidden * (512 + 64) + 512 * 128 * 256 + 128 * 128 * hidden)
dense_ffn = 3 * hidden * 18432 * 3          # 前 3 层稠密 FFN，中间维 18432
emb = 129280 * hidden
act_total = act_routed + shared + mla + dense_ffn + emb
print(f"每个路由专家 {per_expert / 1e6:.1f}M 参数；58 层路由专家合计 {routed / 1e9:.1f}B")
print(f"激活部分重算 {act_total / 1e9:.1f}B（官方口径 37B）")
print(f"总参数重算 {(routed + act_total) / 1e9:.1f}B（官方 671B，差 {(routed + act_total) / 671e9 - 1:+.1%}）")

ratio = 37 / 671
ridge = 989e12 / 3.35e12
print(f"激活比 {ratio:.1%}；H100 bf16 拐点 {ridge:.0f} FLOP/byte")
print(f"稠密 37B 跨拐点批 {ridge:.0f} token；MoE 跨拐点批 {ridge / ratio:.0f} token")
print(f"MoE 在 B=64 的算术强度 {64 * ratio:.1f} FLOP/byte")

for B in (1, 4, 16, 32, 64):
    touched = 256 * (1 - (1 - 8 / 256) ** B)
    print(f"批 {B:2d}: 每层约摸到 {touched:5.1f}/256 个专家（{touched / 256:.0%}）")

print(f"FP8 权重 671 GB：单卡读一遍 {671 / 3350 * 1000:.0f} ms；EP=320 每卡 {671 / 3350 * 1000 / 320:.2f} ms")
print(f"dispatch 每 token 每层 {8 * hidden * 2 / 1024:.0f} KiB；58 层往返 {8 * hidden * 2 * 2 * 58 / 1e6:.1f} MB")
```

```output
每个路由专家 44.0M 参数；58 层路由专家合计 653.9B
激活部分重算 35.8B（官方口径 37B）
总参数重算 689.7B（官方 671B，差 +2.8%）
激活比 5.5%；H100 bf16 拐点 295 FLOP/byte
稠密 37B 跨拐点批 295 token；MoE 跨拐点批 5354 token
MoE 在 B=64 的算术强度 3.5 FLOP/byte
批  1: 每层约摸到   8.0/256 个专家（3%）
批  4: 每层约摸到  30.5/256 个专家（12%）
批 16: 每层约摸到 102.0/256 个专家（40%）
批 32: 每层约摸到 163.3/256 个专家（64%）
批 64: 每层约摸到 222.4/256 个专家（87%）
FP8 权重 671 GB：单卡读一遍 200 ms；EP=320 每卡 0.63 ms
dispatch 每 token 每层 112 KiB；58 层往返 13.3 MB
```

按这套超参重算，激活部分约 35.7B（官方 37B），总参数约 690B（官方 671B，差 +2.8%）。差额来自官方没有逐模块公开拆解（可能的共享参数、未计入项或舍入），这里只用来确认数量级一致，**官方口径仍是 671B / 37B**。

## 常见误区

1. **「MoE 只算 37B，所以和 37B 稠密一样快」。** 只有批很小（几个 token）时近似成立；批只要上到几十，权重流量回到 671B 量级，算力需求才是 37B 的水平。
2. **拿「平均负载」规划 EP。** EP 一步由最忙槽位决定；吞吐按平均值估会高估 30% 以上，必须看每个槽位的分布。
3. **以为 EPLB 是「改路由」。** EPLB 改的是物理槽位到逻辑专家的映射，路由分布本身不变；它治的是部署不均，不治模型本身的热点。
4. **开了 EP 就一定能省显存。** 没开 EPLB 时热点专家会让某些卡成为瓶颈；EP 组越大，padding 与同步的代价越大。
5. **把节点受限路由当成纯粹的模型技巧。** 它也是通信决策：DeepSeek-V3 的 M=4 就是为了把每 token 的跨节点流量压住（NVLink 160 GB/s vs IB 50 GB/s，约 3.2 倍，该报告口径）。

下一步：[并行与通信]({{base}}/project/llm-inference/parallel-comm/) 把 EP 的两次 all-to-all 放回集合通信的通用开销模型里，看它为什么小消息吃亏、又什么时候能被计算盖住。
