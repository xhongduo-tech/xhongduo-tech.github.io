---
title: 容量规划、调度与故障恢复
summary: 预填充池与解码池的比例不是拍的：它约等于 (L/O) × (R_d/R_p)——输入输出长度比乘以解码/预填充的每卡 token 产出比。D 侧还要同时过「解码算力」与「KV 显存换来的并发」两道关。排队会在代理、P 池、租约、D 的 WAITING_FOR_REMOTE_KVS 四道门前累积；故障时 KV 只有 P 显存里一份，能救到什么程度取决于失败策略、租约心跳与路由摘除。
points:
  - 预填充池与解码池的比例怎么定
  - 排队、路由与负载均衡
  - 节点故障时 KV 怎么办
  - 分离部署的容量曲线
src: "[调度器源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [调度配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [KV 传输配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/kv_transfer.py) · [NIXL 租约设计](https://github.com/vllm-project/vllm/blob/main/docs/design/nixl_kv_cache_lease.md) · [NIXL Connector 指南](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md) · [Mooncake Connector 指南](https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/memory-ledger, llm-inference/metrics, llm-inference/pd-alternatives, llm-inference/pd-transport, llm-inference/pd-vllm, llm-inference/pd-why, llm-inference/distserve, llm-inference/pd-variants]
tags: [PD 分离, 容量规划, 排队, 负载均衡, 故障恢复, KV lease]
---

## 8 张卡，几张做 P、几张做 D

把模型拆成预填充池（P）和解码池（D）之后，第一个工程决策就是配比。常见的拍法是「一半一半」，但两阶段干的活完全不同：P 对每个请求做 $L$ 个 token 的预填充，D 对每个请求做 $O$ 个 token 的解码，并且要一直持有 $(L+O)$ 个 token 的 KV。先写出两条不等式，再谈路由与故障：

- **P 池**：令牌产出率 $R_p$（tokens/s）决定它每秒能完成多少个请求的预填充：$\lambda \le R_p / L_{\text{eff}}$。$L_{\text{eff}}$ 是未命中前缀的 token 数，前缀缓存命中会直接把它压低。
- **D 池**：解码令牌产出率 $R_d$ 给出一条上限 $\lambda \le R_d / O$；同时每个并发解码请求都要占 $(L+O) \times k$ 字节 KV（$k$ 是每 token 字节数，见 [显存账本]({{base}}/project/llm-inference/memory-ledger/)），由 Little 定律，平均在飞解码请求数 $N = \lambda \cdot O \cdot \text{TPOT}$ 不能超过 $N_{\max} = C_d / \text{KV}_{\text{req}}$，于是 $\lambda \le N_{\max} / (O \cdot \text{TPOT})$。此外 `max_num_seqs`（默认 128，`vllm/config/scheduler.py:43`）也封顶并发。

{{fig:pd-capacity-ratio|容量方程与四组长度下的配比表：输入远长于输出时 P 反而占大头，输入短输出长时 P 只需很少几张卡。}}

把两条「算力时间」上限相等，得到比例：

$$\frac{n_p}{n_d} \approx \frac{L / R_{p,\text{gpu}}}{O / R_{d,\text{gpu}}} = \frac{L}{O} \times \frac{R_{d,\text{gpu}}}{R_{p,\text{gpu}}}$$

同构卡上 $R_{p,\text{gpu}}$ 通常是 $R_{d,\text{gpu}}$ 的 5–20 倍（预填充是算力密集的大矩阵乘，解码是逐 token 读全部权重与 KV）：量级估计取 10k 与 1k tok/s，比值 0.1。于是 4096 输入 / 512 输出时 $n_p/n_d \approx 0.8$，接近 1:1；但 8192 输入 / 256 输出时是 3.2，P 要占大头；1024 输入 / 2048 输出时只有 0.05，P 几乎不需要专卡。**「固定比例」只在固定长度分布下成立**——线上长度分布一变，配比就要跟着滑动，这也是为什么同构卡上的弹性部署比异构固化更常见。

上表只平衡了算力时间，没算 D 的显存。用一个 8 卡算例把四条约束一起摊开：

```python
L, O, tpot = 4096, 512, 0.05          # 输入 / 输出 / 每 token 延迟预算（s）
k = 128 * 1024                         # 每 token KV 字节（GQA 8B 形状）
kv_req_gb = (L + O) * k / 1024**3      # 单请求 KV
rp_gpu, rd_gpu = 10000, 1000           # 每卡吞吐，量级估计（tok/s）
kv_gb_per_gpu = 51                     # 每卡留给 KV 的显存，见 memory-ledger
print(f"单请求 KV = {kv_req_gb:.3f} GiB，每 D 卡最多 {kv_gb_per_gpu / kv_req_gb:.0f} 个并发")
for np_, nd in ((4, 4), (3, 5), (2, 6), (6, 2)):
    qps_p = np_ * rp_gpu / L
    qps_d_tok = nd * rd_gpu / O
    n_max = nd * kv_gb_per_gpu / kv_req_gb
    qps_d_kv = n_max / (O * tpot)
    q = min(qps_p, qps_d_tok, qps_d_kv)
    print(f"{np_}P{nd}D: P上限 {qps_p:5.2f} | D算力 {qps_d_tok:5.2f} | D并发/KV {qps_d_kv:5.2f} → 取 {q:.2f} QPS，在飞解码 {q * O * tpot:5.1f}")
```

```output
单请求 KV = 0.562 GiB，每 D 卡最多 91 个并发
4P4D: P上限  9.77 | D算力  7.81 | D并发/KV 14.17 → 取 7.81 QPS，在飞解码 200.0
3P5D: P上限  7.32 | D算力  9.77 | D并发/KV 17.71 → 取 7.32 QPS，在飞解码 187.5
2P6D: P上限  4.88 | D算力 11.72 | D并发/KV 21.25 → 取 4.88 QPS，在飞解码 125.0
6P2D: P上限 14.65 | D算力  3.91 | D并发/KV  7.08 → 取 3.91 QPS，在飞解码 100.0
```

读法：4P4D 时瓶颈在 D 的解码算力（7.81 QPS）；3P5D 反而略降到 7.32，因为 P 成了瓶颈；2P6D 掉到 4.88；6P2D 只有 3.91。**最优比例往往不是 1:1，而是让两条线交会的那个点。** 注意算例里每 D 卡能放约 91 个并发（51 GiB ÷ 0.56 GiB），`max_num_seqs` 默认 128 没先顶住；若 KV 量化到 fp8 或换 MLA，$N_{\max}$ 翻倍，D 的并发线会放松，瓶颈转回解码算力。

!!! hint "量级假设不是承诺值"
    $R_{p,\text{gpu}} = 10000$、$R_{d,\text{gpu}} = 1000$ tok/s 与「每卡 51 GiB 留给 KV」都是量级估计。真实配比必须用 `vllm bench serve` 或你在 [benchmarking]({{base}}/project/llm-inference/benchmarking/) 页的方法在自己的模型、卡型、并行度上量出来；把实测的两个 $R$ 代进上面的公式即可。

## 排队、路由与负载均衡

{{fig:pd-capacity-queue|一次请求要过五道门：代理选 P、P 池队列、KV 挂起（租约）、D 的 WAITING_FOR_REMOTE_KVS、D 解码；灰框是需要设置的上限与反压点。}}

PD 把一条队列拆成了两段，每多一段就多一个堵点，也多一个可以背压的阀门：

1. **代理选 P**：示例代理（`toy_proxy_server.py`、`disagg_proxy_demo.py`）都是 `itertools.cycle` 轮询。不看队列深度、不看缓存命中、不看 P 的当前批大小——长提示词扎堆时某个 P 会先堵住。生产路由至少要带健康检查、队列深度/在飞请求数与（更好）前缀命中索引。
2. **P 池排队**：P 侧同样是连续批处理，预填充请求在 waiting 队列里等 `max_num_batched_tokens` 预算与空闲槽位。P 上同时跑的请求数越多，单个请求的 TTFT 越长。
3. **KV 挂起**：P 的 `request_finished` 返回 `delay_free_blocks=True` 后，块按租约（默认 30 秒）挂着等 D 读；D 不在调度器里心跳，租约就会到期回收。这段时间 P 的 KV 被占住，P 的有效缓存容量下降。
4. **D 的 `WAITING_FOR_REMOTE_KVS`**：请求在 D 里已经**预分配**了 KV 块，但不参与调度（`scheduler.py:4192-4207` 见不到 `finished_recving` 就跳过它）。这意味着 D 的显存压力在传输开始前就发生了；大批请求等 D 时，D 看起来「没在跑」但 KV 已经快满。
5. **D 解码**：受 `max_num_seqs` 与 KV 容量封顶，TPOT 约束在跑批里兑现。D 的 waiting 队列越长，P 的块就得靠心跳续得越久。

vLLM 给的容量相关旋钮不多，但都得知道：

| 旋钮 | 默认 | 它管什么 |
| --- | --- | --- |
| `max_num_seqs` | 128（实际按卡分档） | 每 DP rank 的并发上限 |
| `max_num_batched_tokens` | 2048 | 每步 token 预算；P 侧决定预填充批大小 |
| `max_num_inflight_kv_loads` | `None`（不限） | 同时在飞的远端 KV 加载数；`None` 时 waiting 里可堆很多已占块的请求（`config/scheduler.py:79`） |
| `kv_lease_duration` | 30 s | P 块保留时长；心跳区间 = `//6`，每次续 `2/3` |
| `kv_recompute_threshold` | 64 | 远端可拉 token 少于此数时改本地重算 |

**反压的方向**：理想顺序是「先锁 D 的容量，再发 P」。反过来的话，P 算完却没人读，只能等租约过期——白烧一次预填充，还把 P 的 KV 占住。示例代理已经把失败实例摘除（`disagg_proxy_demo.py` 的 `remove_instance_endpoint`）和动态加实例做出来了，但没有「先选 D」这一步；生产系统通常把它交给 PD 感知的路由器（NVIDIA Dynamo、Mooncake Conductor 等，见 [其他变形]({{base}}/project/llm-inference/pd-variants/) 与 [Mooncake]({{base}}/project/llm-inference/mooncake/)）。

还有一个容易被低估的因素：**心跳在 P 的前向循环里发**，不是独立线程（`nixl_kv_cache_lease.md`）。如果 P 的单个前向特别长（超长上下文预填充），心跳会被推迟；默认参数下余量约四倍（间隔 5 秒 vs 续期 20 秒），把 `kv_lease_duration` 调小或 P 的批特别大时要复核。

## 容量曲线：瓶颈随配比切换

{{fig:pd-capacity-curve|8 张同构卡的示意容量曲线：蓝线是 P 侧算力上限、黄线是 D 侧解码算力上限、绿线是 D 侧 KV/并发上限，黑色粗线是三者取小后的实际 QPS。}}

把前面的式子画出来，能看到三条曲线和一条「取小」的合成曲线：

- **P 上限**随 $n_p$ 线性上升，斜率是 $R_p / L$；
- **D 解码上限**随 $n_p$ 线性下降，斜率是 $R_d / O$；
- **D 的 KV/并发上限**也随 $n_p$ 下降，斜率取决于 $C_d / (\text{KV}_{\text{req}} \cdot O \cdot \text{TPOT})$；
- 实际容量是三条线的最小值。**三条线的交点就是最优点**，曲线顶部很平：比例略偏没事；但一旦某条线成为瓶颈，另一侧的卡再加也可能没用。比如图里 P 低于约 3 卡时 P 上限陡降，TTFT 会因排队急剧恶化；D 少于约 4 卡时 KV/并发线先顶住，这时加 P 没有意义。

几个会移动曲线的杠杆：

- **前缀缓存命中**把 $L$ 换成 $L_{\text{eff}}$，等效于抬高 P 上限（斜率变大），最优点向 D 倾；这也是缓存感知路由对 PD 特别值钱的原因（见 [替代方案]({{base}}/project/llm-inference/pd-alternatives/)）。
- **KV 量化 / MLA** 降低 $k$，抬高 $N_{\max}$，放松 D 的并发线。
- **更长输出 $O$** 同时拉低 D 的两条线（更多解码 token、更长 KV 驻留），比例向 D 倾。
- **网络带宽**不直接出现在上面三条线里，但它决定逐层传输能不能被 prefill 计算藏住（见 [KV 传输]({{base}}/project/llm-inference/pd-transport/)）；链路不够时，D 的 waiting 队列会变长，反过来拉低有效容量。

必须诚实的一条：**聚合部署的吞吐曲线通常更高**，因为同一张卡既能做预填充又能做解码，没有双份 KV，也没有跨池搬运。官方文档明说分离本身不提升吞吐（`docs/features/disagg_prefill.md`）。分离换来的是「TTFT 与 ITL 可以分别调、尾部 ITL 可控」——容量规划的目标函数应当是**满足 SLO 的 goodput**，而不是裸 QPS。具体的指标定义见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 节点故障时 KV 怎么办

{{fig:pd-capacity-failure|六类故障下 KV 的命运与恢复路径：从 P 崩溃的整段重算，到 D 崩溃的租约自动回收、读时拒绝与校验失败。}}

分离把 KV 变成一种「有生命周期的临时资源」：它只活在 P 的显存里（除非另有共享 Store），到 D 手里之前靠租约续命。按故障位置分：

1. **P 进程崩溃 / 重启**：KV 随进程消失，D 读不到。若 D 侧 `kv_load_failure_policy="fail"`（默认），请求失败；若设成 `"recompute"`，调度器把坏块驱逐、`num_computed_tokens` 归零、重新排队整体重算（`scheduler.py:4332-4347`）。前提是路由已经把死掉的 P 摘除；否则新请求继续打到死实例上。恢复的代价 = 一次完整预填充。
2. **D 进程崩溃**：P 侧的块等租约到期自动回收。有 D 心跳时每次续 20 秒；心跳停后约 20 秒过期，P 回收。旧设计是单一 480 秒超时（`VLLM_NIXL_ABORT_REQUEST_TIMEOUT`），D 死后 P 要抱着几 GB 死块等 8 分钟——这就是 PR #41383 把机制改成「短租约 + 心跳」的起因（`docs/design/nixl_kv_cache_lease.md`）。
3. **D 长时间排队**：D 的心跳不断续期，块一直保留，排到即读。但 P 的 KV 被长期占住，前缀缓存容量与可接纳的新 P 请求都会受影响。所以需要限制在飞请求数（`max_num_inflight_kv_loads` 或路由器侧的并发上限）；否则「慢」会演化成「P 侧内存不足」。
4. **网络抖动 / 链路故障**：NIXL 传输失败或通知丢失，`vllm:nixl_num_failed_transfers` 上升；Mooncake Transfer Engine 有多 NIC 端点池与备用路径重投（`transfer-engine/index.md`「Fault Handling」），NIXL 靠 UCX 重试与完成通知。若故障拖过租约，读请求会被 D 拒绝（见下条）。监控上：`vllm:nixl_num_kv_expired_reqs` 高说明 `kv_lease_duration` 太短；`failed_transfers` 高说明链路或握手有问题。
5. **读时租约已过**：P 在 `kv_transfer_params` 里导出 `remote_blocks_expiry_time` 与 `remote_lease_extension`，D 在发起读前按握手测得的时钟偏移换算并比对，临近到期就拒绝读取，日志报 "Potentially invalid KV blocks"（`nixl_kv_cache_lease.md`「Stale read protection」）。没有这道保护，NIXL 读已回收的块会「成功」拿到别的请求的 KV，表现为输出错乱或 NaN logits——这是比请求失败更糟的静默损坏。
6. **加载了坏数据**：`enable_kv_checksum=true`（默认关）时 P 算每块校验和、D 加载后比对；不符或无法校验走同一失败策略。同步加载失败更严重：那一 step 的前向已经跑在不完整 KV 上，调度器会从第一个坏块起把所有受影响块驱逐、受影响请求抢占重算或失败（`scheduler.py:4349-4430`）。

**故障域与冗余**：如果 P 与 D 共用一台机，节点故障会同时带走两个池；跨机分离则多了网络这个故障域。P 池只有 1 个实例时它是预填充的单点（SPOF）——所有请求的 TTFT 都压在它身上；生产中更常见的是 $N+1$ 的 P 池与多 D，再加一层「P 健康检查 + 从路由表摘除」。如果业务受不了 P 崩溃带来的重算代价，有两个方向：把 KV 写进共享层（Mooncake Store 或 LMCache，见 [Mooncake]({{base}}/project/llm-inference/mooncake/) 与 [KV 卸载路径]({{base}}/project/ai-servers/kv-offload-path/)），或让路由在 P 失败时把请求回退到聚合实例本地重算。

!!! warning "两个默认值最容易被忽略"
    - `kv_load_failure_policy` 的默认值是 `"fail"`，不是重算。想要「读不到就本地重算」必须显式写 `"recompute"`。
    - `enable_kv_checksum` 默认关；它需要在 P 与 D 两侧都打开、需要 Triton，且前缀缓存命中后的首个加载块要与 P 的块对齐。不开就接受静默损坏风险。

## 常见误区

1. **按平均长度定比例**：长度分布的长尾决定 $L$ 与 $O$ 的有效值；用平均值会低估 P 与 D 的峰值压力。
2. **只看算力不看 D 的 KV**：$O$ 一大，$N_{\max}$ 先顶住；这时加 P 没用，要加 D 或降低每 token 字节数。
3. **以为比例可以一次定死**：上下文长度、前缀命中率、输出长度都会改变最优点；同构卡上应当按实测曲线滑动。
4. **用轮询当负载均衡**：不看队列、不看缓存、不看 KV 命中，会把热点与长请求都堆到同一个实例。
5. **忽视 D 侧 waiting 已占块与 P 侧租约占块**：两边的显存都在「传输前/传输中」被吃掉，只看 running 批次会超卖。
6. **以为分离本身提吞吐**：官方文档明确说不提高；它的收益是 SLO 分离。要用吞吐来论证 PD，必须同时给出 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 的对照。

## 接到下一页

容量规划的边界算清楚后，最后一个问题是：如果不分离，有没有更便宜的办法把 ITL 尾巴压下去？下一站：[替代方案：分块预填充、混合部署与缓存感知路由]({{base}}/project/llm-inference/pd-alternatives/)。要回头看传输时间与重叠条件，见 [KV 传输]({{base}}/project/llm-inference/pd-transport/)；连接器与失败回退的源码细节见 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；上游的动机与论文变形见 [为什么要分离]({{base}}/project/llm-inference/pd-why/)。
