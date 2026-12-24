---
title: 服务化：路由、负载均衡、SLO 与弹性伸缩
summary: 副本一多，瓶颈就从「一个引擎的内部」挪到了「请求被谁接走」。轮询不看状态，最少负载只看队列，缓存感知把「这个副本已经缓存了多长的前缀」算进代价（Dynamo：cost = w×prefill_blocks + decode_blocks）。SLO 要靠两处闸门守住：API 进程的 503 准入与路由层的排队；弹性伸缩的敌人是冷启动——权重读取、编译、图捕获加起来可达分钟级。
points:
  - 路由策略：轮询、最少负载、缓存感知
  - SLO 驱动的准入与限流
  - 弹性伸缩与冷启动
src: "[NVIDIA Dynamo Router Guide](https://docs.nvidia.com/dynamo/v1.0.0/components/router/router-guide) · [vLLM Data Parallel Deployment](https://github.com/vllm-project/vllm/blob/main/docs/serving/data_parallel_deployment.md) · [vLLM 准入配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [vLLM 准入实现](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/async_llm.py) · [vLLM llm-d 集成文档](https://github.com/vllm-project/vllm/blob/main/docs/deployment/integrations/llm-d.md) · [vLLM KV 事件](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_events.py)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/cluster-scheduling, llm-inference/benchmarking, llm-inference/metrics, llm-inference/prefix-caching, llm-inference/vllm-perf, llm-inference/deepinfer-overview, inference-deployment/cloud-cost, inference-deployment/cloud-k8s]
tags: [路由, 负载均衡, 缓存感知, SLO, 准入控制, 限流, 弹性伸缩, 冷启动]
---

## 一个现场：三个副本，同一段前缀各算一遍

假设有 4 个 8 卡副本在服务一个对话产品，每个请求都带同一段 2000 token 的系统提示 + RAG 文档。开轮询的话，同样一段前缀会被均匀撒到 4 个副本，每个副本都要各自算一遍 prefill；[prefix caching]({{base}}/project/llm-inference/prefix-caching/) 在每个副本内部生效，但**跨副本不共享 KV**，于是缓存命中率最多只有 1/4 左右。这不是模型慢，是请求被送错了地方。

服务化要处理的问题因此分三层：请求**路由**到哪个副本、副本**接不接**（准入与限流）、负载变了**加不加副本**（弹性伸缩与冷启动）。这一页按这个顺序讲，指标定义沿用 [指标与 SLA]({{base}}/project/llm-inference/metrics/)，压测口径见 [怎么测才可信]({{base}}/project/llm-inference/benchmarking/)。

## 路由放在哪一层

一个 LLM 服务里通常有三处「选谁」：

1. **网关 / 全局路由器**：在多个副本（或多个 Pod、多个模型）之间选；缓存感知路由与 SLO 路由都在这一层。
2. **引擎内部的 DP 负载均衡**：vLLM 开 `--data-parallel-size` 时，API server 要在若干 DP rank 之间分请求。官方部署文档写得很直白：把请求在 DP rank 间做负载均衡总是有好处的，在线部署还可以利用每个 DP 引擎的状态——当前已调度和排队的请求、以及 KV 缓存状态——来优化，因为各 DP 引擎的 KV 缓存相互独立、前缀缓存的收益要靠「有方向地送 prompt」最大化（[vLLM Data Parallel Deployment](https://github.com/vllm-project/vllm/blob/main/docs/serving/data_parallel_deployment.md)）。
3. **前端进程之间**：vLLM 在多 API server 进程启动时，多个进程共用监听 socket、各自只在本地连接数最小时才 `accept`（`vllm/entrypoints/launchers/launcher.py` 的 `_least_loaded`），这是 TCP 连接级的「最少负载」，不是请求级。

DP 有两种模式：**内部负载均衡**（单入口，`--data-parallel-size=4`）和**外部负载均衡**（`--data-parallel-external-lb` 或每 rank 一个进程），后者由外部 LB 把请求分到各 replica；对 DP 引擎，MoE 模型的注意力 DP 组仍然要靠 DP coordinator 做波次同步（`vllm/v1/engine/coordinator.py`），所以「路由」与「同步」是两件必须分清的事：路由决定请求去哪个副本，同步决定所有副本要不要一起走这一步。

## 三种路由策略与代价函数

### 轮询（round-robin）：不读状态

轮询轮流把请求发给每个副本，不看队列、不看缓存。优点是零状态、零依赖、绝对公平（每个副本收到的请求数相等）；缺点就是开头那个现场：共享前缀被打散，缓存浪费；慢副本收到的请求和快副本一样多，会积压。它适合「请求互不相关、副本同构、流量平稳」的场景，也是很多路由器（包括 Dynamo）的默认模式。

### 最少负载（least-load）：只看队列 / 活跃序列

最少负载选「当前最闲」的副本：常见口径有最少连接数、最少在途请求数、最少排队 token 数、或最少的活跃解码序列。它的好处是响应快副本、压住尾延迟；坏处是它完全无视缓存位置——一个副本可能刚刚缓存了请求的前缀，但只要它比别的副本多 1 个在途请求，请求就会被送去别处重新预填充。在「前缀复用高」的负载里，最少负载常常输给缓存感知。

### 缓存感知（prefix-aware）：把缓存命中写进代价

NVIDIA Dynamo 的 KV Router 给了这派一个清晰的公式（[Router Guide](https://docs.nvidia.com/dynamo/v1.0.0/components/router/router-guide)）：

$$\text{cost} = w \times \text{prefill\_blocks} + \text{decode\_blocks}$$

- `prefill_blocks`：需要新算预填充的 token 数 ÷ 块大小，命中缓存越多它越小；
- `decode_blocks`：由请求的输入长度与该副本的活跃序列估计的「解码负载」，请求完成、块被释放时更新；
- $w$：`--router-kv-overlap-score-weight`，默认 1。调大偏向缓存命中（利 TTFT），调小偏向负载均衡（利 ITL）；设为 0 就退化成纯负载均衡。

{{fig:serving-routing|三个副本的缓存与解码负载不同，三种策略给出三个选择。数字（缓存 2/5/8 块、解码 10/5/9 块）与代价函数直接取自 Dynamo 文档的示例：cost 18 / 10 / 11，即使 Worker 3 命中最多，也因解码更忙而排在第二。}}

选择规则很简单：算每个副本的 cost，选最低的；`--router-temperature` 默认 0（确定性选最低），调高会对归一化的 cost 做 softmax 采样，用一点随机性换负载分散。路由器还要知道「每个副本缓存了什么」：要么读引擎发出的 KV 块事件（Dynamo 默认开启，`--no-router-kv-events` 关掉后改为按路由结果预测 + TTL 过期，默认 120 s），要么依赖周期性的状态上报。

llm-d 走的是同一条路：读 vLLM 的 KV-cache 事件，把请求送到已经持有其前缀的副本，而不是轮询（[llm-d 集成文档](https://github.com/vllm-project/vllm/blob/main/docs/deployment/integrations/llm-d.md)）。vLLM 侧负责发事件：`vllm/distributed/kv_events.py` 用 ZMQ 发布块的创建与释放（`EventBatch` 里带块哈希与时间戳），这正是缓存感知路由能拿到「哪个副本有什么」的数据来源。

### 缓存感知的代价：热点与状态陈旧

- **热点副本**：热门前缀被引到同一个副本，它的解码队列先满——这就是为什么要有 $w$ 这个旋钮和 `decode_blocks` 这一项。$w$ 设太大时，路由器的行为接近「只认缓存」，热点会更严重；
- **状态陈旧**：块事件有传输延迟，请求到达时副本的缓存可能已被淘汰；Dynamo 用队列阈值把派发延后到真正发送的那一刻，正是为了让路由决策基于最新负载（`--router-queue-threshold`，见下节）；
- **块大小要对齐**：Dynamo 的 `--kv-cache-block-size` 必须与后端一致（vLLM 默认块大小 64，`vllm/config/cache.py`），否则「命中」的估算会系统性偏；
- **冷启动与流量倾斜**：灰色发布、刚扩容出来的副本没有缓存，纯缓存感知会让它一直冷着；常见做法是给新副本一段「探索期」或按最小流量分配请求。

缓存感知也不是无条件赢。把前缀共享比例从 0 拉到 1，轮询与缓存感知的命中率差距随之拉开：比例 0.5 时是 0.241 对 0.420，比例 1.0 时是 0.477 对 0.823（4 副本、每副本 8 个前缀槽的仿真，参数见图下）。共享前缀少（比如每个请求都是一篇独立文档）时两者几乎无差别，缓存感知却多出了状态维护与热点风险；共享前缀多（系统提示、RAG 文档、多轮对话）时，轮询把同一段前缀在每个副本各算一遍，差距就是整段 prefill 重复算的代价。这一页不重复前缀缓存本身的机制（见 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)），只说明路由策略的选择要看共享前缀的占比。

{{fig:serving-routing-sim|仿真结果：横轴是请求落入共享前缀池的比例，纵轴是前缀缓存命中率。两极：比例 0 时两条线重合在 0（冷前缀永不命中），比例 1.0 时轮询 0.477、缓存感知 0.823。}}

## SLO 驱动的准入与限流

路由只解决「送到哪」，不解决「接不接」。队列无界时，服务不会挂，但 TTFT 会随队列长度线性上涨——这时要么在入口拒绝一部分请求（让客户端/网关换实例重试），要么就眼看着 P99 崩掉。

### vLLM 的两道闸门：队列请求数与排队 token 数

vLLM 在 API 进程里提供两个准入上限（`vllm/config/scheduler.py:130-165` 的 docstring 是最准确的说明书）：

| 参数 | 上限对象 | 官方给出的定法 |
| --- | --- | --- |
| `--max-num-queued-reqs` | 在途请求数（等待 + 运行） | 约 `data_parallel_size × max_num_seqs` 再加期望的队列深度 |
| `--max-num-queued-tokens` | 仍在预填充阶段的 prompt token 总数 | `目标 TTFT × 聚合预填充吞吐` |

几个必须知道的细节（都来自源码 docstring 与实现）：

- 两者都在 **API 服务端进程**判定，统计的是它路由到的**所有 DP rank 的总和**，不是每个 rank 各自的上限（对比 `max_num_seqs` 是按 rank 的）；
- 超限返回 **HTTP 503**，返回语义就是「换一个实例重试」；被拒绝的原因记在指标里（`vllm/v1/metrics/loggers.py` 的 `ADMISSION_REASONS = ("max_num_queued_reqs", "max_num_queued_tokens")`）；
- 默认都是 `None`（不拒绝、队列无界）；
- token 计数是**保守**的：预填充中的请求按完整 `prompt_len` 计，分块进度和前缀命中要到预填充结束才被 API 进程知道，所以会偏早拒——这是 QoS 的安全方向（docstring 明确写了这一点）；
- 实现位置：`AsyncLLM.check_admission()`（`vllm/v1/engine/async_llm.py:355` 起），请求超限抛 `QueueOverflowError` / `MaxQueuedTokensError`。

{{fig:serving-admission|左边是一次突发：积压的 prompt token 越过 20k 的闸门后，到达的请求被 503 拒绝；右边是两个上限的定法，以及它们为什么在 API 进程而不是调度器里做。}}

按官方定法代一个数：对交互式对话定目标 TTFT = 1 s、部署的聚合预填充吞吐为 30k token/s，则 `max_num_queued_tokens ≈ 30{,}000`；如果单个请求就有 30k token，这条闸门意味着「最多容许一个这样的 prompt 在预填充里」。请求数那头：DP=4、`max_num_seqs=256`、再留 256 个队列位，就是 `max_num_queued_reqs ≈ 1{,}280`。

### 路由层的排队：延迟派发而不是拒绝

另一派做法不是拒绝，而是**在路由层排队**。Dynamo 的 `--router-queue-threshold`（默认 2.0）的含义是：当所有 worker 的预填充积压都超过「各自 `max_num_batched_tokens` 的 2.0 倍」时，路由器把新请求先放进优先队列，等有容量再发。官方特意强调这是 **defer dispatch（延迟派发）而不是 rejection（拒绝）**，好处是路由决策能用「真正发出去那一刻」的最新负载。队列策略两种（`--router-queue-policy`）：

- `fcfs`（默认）：按调整后的到达时间排序，优化**尾 TTFT**（谁都不等太久）；
- `wspt`：按 $(1 + priority\_jump) / isl\_tokens$ 排序（Smith 规则），优化**平均 TTFT**——短请求和高优先级请求先走。

优先级来自请求里带 `nvext.agent_hints` 的 `latency_sensitivity`；调高它相当于把到达时间往前挪。这是一种「不改 SLO、只排序」的过载保护。

### 引擎内的优先级与「交叉阻塞」

进入引擎之后还有两层缓冲：

- `--scheduling-policy priority`（默认 `fcfs`）：按请求的 `priority` 值调度，越小越优先；
- **prefill 打断 decode**：On MoE 的 DP+EP 部署里，所有 DP rank 锁步前向，某个 rank 上一条预填充会拖慢所有 rank 的解码。vLLM 的应对是 `--enable-prefill-hold`（默认关，`docs/serving/data_parallel_deployment.md`）：让各 rank 一起短暂扣住 prefill、对齐后一起放行，用 `--prefill-hold-ttft-weight`（默认 1.0）在 TTFT 与 ITL 之间做交换——权重越大扣得越少（保 TTFT），越小扣得越久（保 ITL）。文档里还有 `--prefill-hold-max-wait` 兜底，防止饥饿。

llm-d 在集群层提供的是 SLO 感知的 autoscaling 与 **flow control**（多租户公平性与优先级派发），官方把它列为在集群层而不是单实例内做的事（[vLLM 的 llm-d 文档](https://github.com/vllm-project/vllm/blob/main/docs/deployment/integrations/llm-d.md)）。

### 拒绝之后：重试放大

503/429 不是终点。如果客户端不带退避地立刻重试，入口处会叠加一层「重试流量」，把队列填得更满，形成震荡。常见做法（属于工程常识，不是某个引擎的规范）：只在明确的过载信号上拒、带指数退避 + 抖动重试、网关侧做并发上限/令牌桶、以及让「重试」和「新请求」共享同一个准入计数器，别让重试插队。

## 弹性伸缩与冷启动

扩副本的速度决定了你能守住多少 SLO。冷启动的组成可以用把 `vllm bench startup` 的逐阶段输出当清单（`docs/benchmarking/cli.md`）：**device init → weight loading → torch.compile → JIT warmup → FlashInfer autotuning → CUDA graph capture**，再加上容器拉起 / 镜像拉取与首 token。

{{fig:serving-coldstart|冷启动的示意图（180 s 只是示意，不是承诺值）：权重读取占大头，编译、内核调优、图捕获都是「每个新进程都要重来一遍」的固定税；下面一行是 sleep 模式的保活路径。}}

把每一项展开：

- **权重读取**：下限是 权重字节 ÷ 存储读带宽。DeepSeek-V3 的 FP8 权重是 671 GB：5 GB/s 的本地读速度约 134 s，2 GB/s 约 336 s，10 GB/s 约 67 s（都是示例读带宽，换成真实值代进去算）。**MoE + EP** 有一个直接的加速：`--enable-ep-weight-filter`（`vllm/config/parallel.py:340`）让每个 rank 只读自己负责的专家分片（有 EPLB 时还包括初始放置要复制的那些），存储 I/O 随 EP 摊薄；对稠密模型无效。
- **编译与捕获**：`torch.compile`、Triton/FlashInfer 的 JIT 与 autotune、CUDA Graph 捕获，都是每个新进程的必经之路。它们的输入（模型结构、并行度、量化、注意力后端）一变就要重来——所以「改参数」和「扩副本」都会触发。冷启动压测的意义就在于把它们和权重加载分开计时：`vllm bench startup` 的冷启动迭代用空的 `VLLM_CACHE_ROOT` 与 Inductor/Triton 缓存，热启动复用调用者缓存。
- **镜像与节点**：GPU 节点从调度到就绪、镜像分层拉取，往往和权重读取同量级。把权重预置到节点本地盘（node-local cache）或共享高速存储上是常见做法；把大模型放在对象存储上每次冷拉，会把冷启动的账翻倍。

### 用这两条路把「冷」变成「温」

1. **sleep 模式 / 常驻副本**。vLLM 的 `sleep()`（`vllm/entrypoints/llm.py:891`）分三级：level 0 暂停调度但继续接请求（入队不处理）；level 1 把权重卸到 CPU、丢弃 KV 缓存（唤醒后权重还在 CPU，不需要重读磁盘、也不重新编译）；level 2 丢弃参数与 KV、只把剩余 GPU 状态卸到 CPU。`wake_up(tags=...)` 可以只恢复 `weights` / `kv_cache` / `scheduling` 子集。**代价**写在 docstring 里：level 1 需要足够的 CPU 内存放模型权重（671B FP8 就是 671 GB 主机内存），所以它更适合中小模型或预填充副本；HTTP 侧有休眠/唤醒端点（`vllm/entrypoints/serve/dev/sleep/`）。
2. **扩缩容信号**。按 GPU 利用率扩缩往往太晚：GPU 满时队列已经开始堆了。更贴近 SLO 的信号是排队请求数、排队 token 数、等待时间或 TTFT 的滑动分位数——llm-d 的 autoscaling 文档明确写「scale on real inference signals (queue depth, true demand) rather than raw GPU utilization」。Kubernetes 侧的 HPA/KEDA 自定义指标或 vLLM 的 Prometheus 指标是常见载体（集群侧的调度约束见 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/)）。
3. **弹性 EP 与 DP 扩缩**。单实例内部，vLLM 提供 `--enable-elastic-ep`（`vllm/config/parallel.py:434`：为 DP/EP 使用无状态的 NCCL 组）与 `elastic_ep_max_dp_size`；DP coordinator 能处理 `SCALE_ELASTIC_EP` 通知并增减引擎（`vllm/v1/engine/coordinator.py`），目的是在节点增减时不必整实例重启。
4. **分离预填充 / 解码**后，两个池可以按不同的信号独立伸缩：预填充看 token 积压与 TTFT，解码看并发与 ITL。这是部署形态的收益，也意味着两份冷启动预算。

## 把数算一遍

```python
import random

def routing_sim(hot_share, seed=7, reps=4, n=4000, k=64, slots=8):
    """4 个副本、每副本 slots 个前缀槽（LRU）。请求以 hot_share 的概率抽 Zipf 池（k 个），否则是冷前缀。"""
    rng = random.Random(seed)
    w = [1 / (i + 1) ** 1.1 for i in range(k)]
    tot = sum(w)
    cw, acc = [], 0.0
    for x in w:
        acc += x / tot
        cw.append(acc)

    def pick():
        r = rng.random()
        for i, a in enumerate(cw):
            if r <= a:
                return i
        return k - 1

    def lru_add(cache, pid):
        if pid in cache:
            cache.remove(pid)
        cache.append(pid)
        if len(cache) > slots:
            cache.pop(0)

    hits = {"rr": 0, "ca": 0}
    caches = {"rr": [[] for _ in range(reps)], "ca": [[] for _ in range(reps)]}
    for i in range(n):
        pid = pick() if rng.random() < hot_share else -1
        c = caches["rr"][i % reps]
        if pid >= 0 and pid in c:
            hits["rr"] += 1
        if pid >= 0:
            lru_add(c, pid)
        owner = [j for j in range(reps) if pid >= 0 and pid in caches["ca"][j]]
        if owner:
            hits["ca"] += 1
            j = owner[0]
        else:
            j = min(range(reps), key=lambda t: (len(caches["ca"][t]), (t - i) % reps))
        if pid >= 0:
            lru_add(caches["ca"][j], pid)
    return hits["rr"] / n, hits["ca"] / n

for hs in (0.2, 0.5, 0.8):
    rr, ca = routing_sim(hs)
    print(f"hot_share={hs:.1f}: 轮询命中 {rr:.3f}，缓存感知命中 {ca:.3f}（+{ca - rr:.3f}）")

# 命中省下的预填充时间：1024 token 输入，单副本预填充吞吐 12k tok/s（量级估计）
in_len, prefill_tps, hit_frac = 1024, 12000, 0.8
print(f"1024 token 预填充 ≈ {in_len / prefill_tps * 1000:.0f} ms；命中 {hit_frac:.0%} 省 {in_len * hit_frac / prefill_tps * 1000:.0f} ms")

# 准入上限
target_ttft_s, agg_prefill_tps = 1.0, 30000
print(f"max_num_queued_tokens ≈ {target_ttft_s * agg_prefill_tps:,.0f} token")
dp, max_num_seqs, queue_depth = 4, 256, 256
print(f"max_num_queued_reqs ≈ {dp * max_num_seqs + queue_depth:,}（{dp}×{max_num_seqs} + {queue_depth}）")

# 冷启动的权重项
weights_gb = 671
for bw in (2, 5, 10):
    print(f"671 GB FP8 ÷ {bw} GB/s = {weights_gb / bw:.0f} s")
```

```output
hot_share=0.2: 轮询命中 0.095，缓存感知命中 0.171（+0.076）
hot_share=0.5: 轮询命中 0.241，缓存感知命中 0.420（+0.179）
hot_share=0.8: 轮询命中 0.389，缓存感知命中 0.655（+0.267）
1024 token 预填充 ≈ 85 ms；命中 80% 省 68 ms
max_num_queued_tokens ≈ 30,000 token
max_num_queued_reqs ≈ 1,280（4×256 + 256）
671 GB FP8 ÷ 2 GB/s = 336 s
671 GB FP8 ÷ 5 GB/s = 134 s
671 GB FP8 ÷ 10 GB/s = 67 s
```

读法：hot_share 从 0.2 升到 0.8，缓存感知相对轮询多拿 8 到 27 个百分点的命中率；命中 80% 的 1024 token 请求能省下约 68 ms 的 prefill——在 TTFT 预算只有 300–800 ms 的对话场景里，这是主干量级。准入那头，30k token 的闸门是一个「大 prompt 就等于一个在途名额」的设置，要按你的长度分布定。

## 常见误区

1. **只看 GPU 利用率扩缩容。** GPU 满之前队列已经堆了；按排队深度 / TTFT 扩缩才追得上 SLO。
2. **开了路由队列阈值就等于限流。** Dynamo 的 `--router-queue-threshold` 是延迟派发不是拒绝；真扛不住时仍需要上层丢弃或过载保护。
3. **缓存感知权重越高越好。** $w$ 越大越容易把热点前缀的请求堆到同一个副本；要先看 `decode_blocks` 再调 $w$。
4. **把 `max_num_queued_reqs` 按每 rank 设。** 它在 API 进程跨 DP rank 汇总；`DP×max_num_seqs + 队列深度` 才是同量级的起点。
5. **把冷启动当成「拉镜像」一件事。** 权重读取 + 编译 + 调优 + 图捕获才是大头；只优化镜像解决不了。
6. **以为 sleep 保活对任何模型都行。** level 1 要把权重放 CPU，671B FP8 就是 671 GB 主机内存；大模型更适合「常驻最小副本池 + 分离部署」而不是全量休眠。

下一步：[怎么测才可信]({{base}}/project/llm-inference/benchmarking/) 回答这些策略怎么被验证——路由、准入、伸缩的收益，必须在一套可复现的负载下才谈得上比较。
