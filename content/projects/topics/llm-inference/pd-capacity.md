---
title: 容量规划、调度与故障恢复
summary: 8 张卡给预填充与解码各分几张？把每卡算力、整块显存、持有时间和共享出口统一换成请求每秒。比较最优配比与多个配比打平的反例，再沿 NIXL 调度器跟踪在途请求、续租和失败恢复。
points:
  - 预填充池与解码池的比例怎么定
  - 排队、路由与负载均衡
  - 节点故障时 KV 怎么办
  - 分离部署的容量曲线
src: "[调度器源码](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/v1/core/sched/scheduler.py) · [调度配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) · [KV 传输配置](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/config/kv_transfer.py) · [NIXL 租约设计](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/design/nixl_kv_cache_lease.md) · [NIXL Connector 指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/nixl_connector_usage.md) · [Mooncake Connector 指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/mooncake_connector_usage.md) · [NIXL 心跳实现](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py) · [v0.35.0 服务默认值](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py) · [v0.35.0 NIXL 指标](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/memory-ledger, llm-inference/metrics, llm-inference/pd-alternatives, llm-inference/pd-transport, llm-inference/pd-vllm, llm-inference/pd-why, llm-inference/distserve, llm-inference/pd-variants]
tags: [PD 分离, 容量规划, 排队, 负载均衡, 故障恢复, KV lease]
---

## 8 张卡，几张做 P、几张做 D

假设 8 张同构卡，每张卡独立运行一个完整副本，预填充池 P 与解码池 D 互不借卡。每个请求有 $L$ 个输入词元，向 D 收取 $O$ 次解码步的工作量。若 P 已经向用户发出首个词元，D 只需生成余下部分，就要按真实分工重算 $O$。下面先假设所有请求长度相同，无前缀复用。

将每张卡处理 P、D 的吞吐分别记为 $r_p$ 和 $r_d$，单位均为词元每秒。若只看计算，每张 P 每秒最多处理 $r_p/L$ 个请求，每张 D 为 $r_d/O$ 个请求。若卡数可连续切分，平衡处有

$$\frac{n_p}{n_d}=\frac{L}{O}\frac{r_d}{r_p}$$

{{fig:pd-capacity-ratio|只看两个计算池时，四组输入输出长度对应的配比。需要独立运行时两边至少各留一张卡。}}

取 $r_p=10000$、$r_d=1000$。4096 输入、512 次解码得到 0.8，即连续解约为 3.56P 与 4.44D。除了卡数只能取整数，还要补上两道约束。

- **D 的驻留容量。** 假设每个请求从进入 D 起按最大长度预留整块，直到结束。每个副本可用容量为 $C$，每请求预留 $S$，则单卡能装 $\lfloor C/S \rfloor$ 个。各副本剩下的零头不能拼到一起。稳态下由 Little 定律，平均持有量等于每秒完成量乘平均持有时间 $W$。若忽略其余限制，这一项给出 $n_d \lfloor C/S \rfloor/W$ 的上限。
- **共享出口。** 若每个请求从 P 发往 D 的净数据量为 $X$，出口可用的有效载荷速率为 $B$，则还受 $B/X$ 约束。和上面的 $S$ 区别在于，D 随后生成的词元不需要 P 提前发过来。

本例假设固定 50 ms 一步，D 持有时间为 512 × 0.05 = 25.6 秒，忽略加载和排队。每个词元 128 KiB，64 个词元一块。先按网络充足分析，再只把共享出口限制为 3 GB/s。

```python
from math import ceil

L, O, step = 4096, 512, 0.05
rp, rd = 10000, 1000
k, block = 128 * 1024, 64
reserve = ceil((L + O) / block) * block * k
transfer = L * k
capacity = 51 * 2**30
slots = capacity // reserve
assert slots * reserve <= capacity < (slots + 1) * reserve
print("每请求预留 MiB、传输 MiB、每卡槽位", reserve // 2**20,
      transfer // 2**20, slots)
print("配比   P计算   D计算   D驻留   取小值   再限网")
for p in range(1, 8):
    d = 8 - p
    qp, qd, qm = p * rp / L, d * rd / O, d * slots / (O * step)
    q = min(qp, qd, qm)
    print(f"{p}P{d}D  {qp:5.2f}   {qd:5.2f}   {qm:5.2f}   "
          f"{q:5.2f}   {min(q, 3e9 / transfer):5.2f}")
```

```output
每请求预留 MiB、传输 MiB、每卡槽位 576 512 90
配比   P计算   D计算   D驻留   取小值   再限网
1P7D   2.44   13.67   24.61    2.44    2.44
2P6D   4.88   11.72   21.09    4.88    4.88
3P5D   7.32    9.77   17.58    7.32    5.59
4P4D   9.77    7.81   14.06    7.81    5.59
5P3D  12.21    5.86   10.55    5.86    5.59
6P2D  14.65    3.91    7.03    3.91    3.91
7P1D  17.09    1.95    3.52    1.95    1.95
```

**先验算能不能装下。** 51 GiB 等于 52224 MiB。90 份各占 576 MiB，还剩 384 MiB。第 91 份会超出 192 MiB。若先把单请求容量取成 0.56 GiB 再做除法，或用四舍五入计算槽位，就有超卖风险。vLLM 会按需分配分页缓存，这里的整段预留是给定假设下的保守策略。

**再看哪个配比值得上机。** 网络充足时 4P4D 的计算上限为 7.81 个请求每秒，平均持有 200 份，即均匀分配时每卡 50 份，小于 90。此处继续缩小 KV 对这个模型的吞吐上限没有帮助。若只有 3 GB/s，单请求发送 512 MiB，网络上限为 5.59 个请求每秒。3P5D、4P4D 与 5P3D 打平。此时更值得量的是排队余量与故障后哪一池先失去服务能力。

!!! hint "怎样替换教学输入"
    示例只在 CPU 上核算约束。应在相同的模型、负载与服务目标下测出同一工作点上的每卡吞吐和驻留时间。把异步加载、等待调度和尾部请求都算到持有时间里。若请求的长度和寿命正相关，按请求记录字节数随时间的积分。不同运行中分别找到的最高吞吐和最低延迟通常不能一起代入。

## 排队、路由与负载均衡

{{fig:pd-capacity-queue|一次请求要过五道门：代理选 P、P 池队列、KV 挂起（租约）、D 的 WAITING_FOR_REMOTE_KVS、D 解码；灰框是需要设置的上限与反压点。}}

以下按 vLLM 开发快照 `15ed2a49` 的 NIXL 拉取路径追踪一条请求。字段默认值按 v0.35.0 的配置类另行标明。具体兼容性见 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)。

1. **代理选 P。** 简单轮询看不到队列、已缓存的前缀和长请求分布。检查请求在代理停留多久，转入 D 的请求有没有因排队尚未送达调度器。
2. **P 池排队。** 当步预算、空闲槽位与已有解码工作共同决定何时开始预填充。只看总吞吐很难发现长请求的等待。
3. **KV 挂起。** P 在 `request_finished` 返回延迟释放标志后持有相应块。尚未送达 D 的请求拿不到 D 调度器的续租保护。
4. **D 等待加载。** 进入 `WAITING_FOR_REMOTE_KVS` 的异步请求已经在 D 侧持有块，不能马上参与解码。加载完成后还可能继续等运行槽位。统计显存时不能只计正在解码的请求。
5. **D 解码。** 对比可用槽位与每步时长。完成交接后，P 收到通知即可释放相应的传输保留。D 解码慢未必意味着 P 必须一直保留这份 KV。

| 参数 | 容易误读的地方 |
| --- | --- |
| `max_num_seqs` 与 `max_num_batched_tokens` | 配置类的 128 与 2048 供构造配置时使用。启动服务会按平台、卡型、使用场景等选值，见[部署清单]({{base}}/project/llm-inference/deploy-checklist/)。另设 `max_num_active_seqs` 还可收紧运行准入。 |
| `max_num_inflight_kv_loads` | 默认 `None`，没有这道额外上限，运行槽满时也不主动借此启动加载。显式设置后，允许符合条件的异步请求在运行槽满时预取，同时限制持有块等待运行的数量。 |
| `max_async_kv_loads_per_step` | 实验性参数，约束单步新开始多少次加载，默认 `None`。不能替代在途上限。 |
| `kv_lease_duration` | P 初始租约默认 30 秒。D 发心跳，P 处理心跳。 |
| `kv_recompute_threshold` | 默认 64，作用在双向复用时 P 从 D 拉回缓存的分支。不能用它推断常规 D 拉 P 时也会跳过短请求。 |

**在途上限已经用满，为什么网络空闲？** `_admits_inflight_kv_load` 同时统计正在加载、已完成仍等槽位、已取消尚未清理三类。下面只复现这一道判断，未模拟其他准入条件。

```python
def admits(limit, loading, ready, aborted):
    return limit is None or loading + ready + aborted < limit

for snapshot in [(0, 3, 1), (0, 3, 0), (2, 2, 0)]:
    print(snapshot, "允许开始一次加载", admits(4, *snapshot))
```

```output
(0, 3, 1) 允许开始一次加载 False
(0, 3, 0) 允许开始一次加载 True
(2, 2, 0) 允许开始一次加载 False
```

第一组中没有传输，仍然没有名额。要追踪的是为什么完成的请求迟迟没有进入运行态，以及已取消的请求何时释放资源。仅看网卡利用率便调高上限，可能把更多 D 显存占满。

**反压在哪里生效？** 将预留 D 容量、代理提交 P、D 入队、实际读块、归还 P 块分别打点。D 发出心跳和 P 处理心跳都依赖各自的前向循环。任意一端长时间停顿都可能错过续租。若请求还滞留在代理，优先控制代理排队时间，单独增加 D 在途上限帮不上忙。

## 容量曲线：瓶颈随配比切换

{{fig:pd-capacity-curve|与上表相同的 8 卡模型，解码步长 50 ms。先看网络充足时三道上限的最小值，再看 3 GB/s 出口如何削平峰值。}}

本例中 P 上限每加一张卡增加约 2.44 个请求每秒。与此同时，D 解码上限下降约 1.95，D 驻留上限下降约 3.52。两条 D 曲线都与 D 卡数成正比，因此在这组假设下，只要 D 卡数非零，解码上限就始终更紧。**没有三条线相交的最优点。** 每一种整数配比都要取最紧的限制，再在这些值里取最大值。

怎样让 D 驻留容量先成为瓶颈？固定其余假设，每卡持有 90 份时，若平均寿命超过 $90 \times 512 / 1000=46.08$ 秒，驻留上限就低于每卡 1000 词元每秒对应的计算上限。例如加载和等待额外消耗 22 秒，合计 47.6 秒，每卡驻留上限只剩约 1.89 个请求每秒。真实系统的批大小和吞吐也会随之改变，应在该工作点重新测量。

前缀复用能减少 P 的工作量，只有 D 也能复用对应块或有其他传输优化时，才可能同步减少 P 到 D 的字节。详见[分离的替代方案]({{base}}/project/llm-inference/pd-alternatives/)。长输出会增加 D 的工作与持有时间，网络争用则会延后交接，详见 [KV 传输]({{base}}/project/llm-inference/pd-transport/)。

容量上限不能代替服务验收。拿相同的设备预算和同一批到达记录，对比混部与分离。记录成功结束且同时满足延迟目标的请求数，除以完整测试时间得到达标吞吐。另列失败率、首段与词元间隔的尾延迟，见[指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 节点故障时 KV 怎么办

{{fig:pd-capacity-failure|六类故障下 KV 的命运与恢复路径：从 P 崩溃的整段重算，到 D 崩溃的租约自动回收、读时拒绝与校验失败。}}

分离把 KV 变成一种「有生命周期的临时资源」：它只活在 P 的显存里（除非另有共享 Store），到 D 手里之前靠租约续命。按故障位置分：

1. **P 崩溃且所需块仅在 P。** 已经转交 D 的请求若走到连接器的加载失败处理，`kv_load_failure_policy="fail"` 默认使请求失败。选择 `"recompute"` 后，`_handle_failed_recving` 会对相应等待请求重置已算词元数并标记加载失败。若代理还没拿到 P 的响应，D 侧策略根本无从触发，必须由代理负责终止或受控重试。
2. **D 在读取前崩溃。** P 将按最后有效截止时间回收。默认租约下，P 更新截止时间时取旧值与「处理时刻加 20 秒」的较大者。若第 5 秒最后一次心跳，初始截止仍是第 30 秒，余下 25 秒。实际回收还受轮询和在途发送影响。
3. **D 长时间排队。** 进入 D 调度器并持续成功续租的请求可能长时间占住 P 的块。限制在途加载只能管住部分 D 侧压力。P 已挂起但尚未发起加载的请求要在代理处另做准入和超时处理。
4. **传输或通知故障。** 分开检查 `vllm:nixl_num_failed_transfers`、`vllm:nixl_num_failed_notifications` 与 `vllm:nixl_num_kv_expired_reqs`。v0.35.0 的通知失败也计入传输失败，不能将两项相加。P 上的租约过期还可能源于代理滞留、D 失联或长前向。先按请求 ID 对齐两端记录，再判断是否要延长租约。
5. **过期风险。** P 导出 `remote_blocks_expiry_time` 与 `remote_lease_extension`。D 在发起读取前和观察到完成时检查带余量的本地期限。即使底层返回成功，也不能接收可能已经被回收复用的块。
6. **加载了坏数据**：`enable_kv_checksum=true`（默认关）时 P 算每块校验和、D 加载后比对；不符或无法校验走同一失败策略。同步加载失败更严重：那一 step 的前向已经跑在不完整 KV 上，调度器会从第一个坏块起把所有受影响块驱逐、受影响请求抢占重算或失败（`scheduler.py:4349-4430`）。

**故障域与冗余**：如果 P 与 D 共用一台机，节点故障会同时带走两个池；跨机分离则多了网络这个故障域。P 池只有 1 个实例时它是预填充的单点（SPOF）——所有请求的 TTFT 都压在它身上；生产中更常见的是 $N+1$ 的 P 池与多 D，再加一层「P 健康检查 + 从路由表摘除」。如果业务受不了 P 崩溃带来的重算代价，有两个方向：把 KV 写进共享层（Mooncake Store 或 LMCache，见 [Mooncake]({{base}}/project/llm-inference/mooncake/) 与 [KV 卸载路径]({{base}}/project/ai-servers/kv-offload-path/)），或让路由在 P 失败时把请求回退到聚合实例本地重算。

!!! warning "两个默认值最容易被忽略"
    - `kv_load_failure_policy` 的默认值是 `"fail"`，不是重算。想要「读不到就本地重算」必须显式写 `"recompute"`。
    - `enable_kv_checksum` 默认关；它需要在 P 与 D 两侧都打开、需要 Triton，且前缀缓存命中后的首个加载块要与 P 的块对齐。不开就接受静默损坏风险。

## 常见误区

1. **按平均长度定比例**：长度分布的长尾决定 $L$ 与 $O$ 的有效值；用平均值会低估 P 与 D 的峰值压力。
2. **只看算力不看 D 的 KV。** 请求持有时间变长或每卡可用槽位下降，都可能让驻留上限先于计算上限触顶。
3. **以为比例可以一次定死**：上下文长度、前缀命中率、输出长度都会改变最优点；同构卡上应当按实测曲线滑动。
4. **用轮询当负载均衡**：不看队列、不看缓存、不看 KV 命中，会把热点与长请求都堆到同一个实例。
5. **忽视 D 侧 waiting 已占块与 P 侧租约占块**：两边的显存都在「传输前/传输中」被吃掉，只看 running 批次会超卖。
6. **以为分离本身提吞吐**：官方文档明确说不提高；它的收益是 SLO 分离。要用吞吐来论证 PD，必须同时给出 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 的对照。

## 接到下一页

容量规划的边界算清楚后，最后一个问题是：如果不分离，有没有更便宜的办法把 ITL 尾巴压下去？下一站：[替代方案：分块预填充、混合部署与缓存感知路由]({{base}}/project/llm-inference/pd-alternatives/)。要回头看传输时间与重叠条件，见 [KV 传输]({{base}}/project/llm-inference/pd-transport/)；连接器与失败回退的源码细节见 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；上游的动机与论文变形见 [为什么要分离]({{base}}/project/llm-inference/pd-why/)。
