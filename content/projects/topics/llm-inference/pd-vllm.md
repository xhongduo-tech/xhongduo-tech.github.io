---
title: vLLM 的 PD 实现：连接器家族
summary: 沿 NIXL 拉取路径追踪从提交到回收的块，复现早到心跳、读取余量与失联三种边界。另对照 Mooncake 开发快照与 v0.35.0，区分代理要串行交接还是两侧并发。
points:
  - 分离连接器的抽象与生命周期
  - NixlConnector、MooncakeConnector、LMCache 各自怎么接
  - 预填充侧与解码侧的配置
  - 端到端请求怎样串起来
src: "[vLLM 分离式预填充文档](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/disagg_prefill.md) · [NIXL Connector 使用指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/nixl_connector_usage.md) · [Mooncake Connector 使用指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/mooncake_connector_usage.md) · [KVConnectorBase_V1 源码](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [KVTransferConfig](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/config/kv_transfer.py) · [NIXL 缓存租约设计](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/design/nixl_kv_cache_lease.md) · [NIXL 仓库](https://github.com/ai-dynamo/nixl) · [Mooncake 仓库](https://github.com/kvcache-ai/Mooncake) · [NIXL 心跳实现](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py) · [NIXL 兼容矩阵](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/nixl_connector_compatibility.md) · [Mooncake 兼容矩阵](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/mooncake_connector_compatibility.md) · [v0.35.0 Mooncake 实现](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/ascend-pd, llm-inference/pd-capacity, llm-inference/pd-transport, llm-inference/pd-why, llm-inference/scheduler, llm-inference/pd-alternatives, llm-inference/pd-variants]
tags: [PD 分离, vLLM, KV 连接器, NIXL, Mooncake, LMCache]
---

## 一次交接，四个问题

!!! warning "先对齐源码版本"
    本页按 vLLM 开发快照 [15ed2a49](https://github.com/vllm-project/vllm/tree/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034) 解释。压测章节用的是 v0.35.0，该发布版的 `MooncakeConnector` 不做逐层保存。不要把开发快照中的逐层配置直接套在发布版上。正文只在 CPU 上复核判断逻辑，未搭建分布式推理服务。

两个 vLLM 实例，一个只做预填充（P），一个只做解码（D），中间的 KV 怎么过去？这不是一个「拷贝函数」能收尾的问题，它至少包含四个必须由框架回答的问题：

1. **谁决定搬多少**：D 在调度前得知道远端能供多少 token、是同步还是异步加载。
2. **块什么时候能释放**：P 算完不等于完事，D 还没来读之前块不能复用；但 D 死了也不能永远占着。
3. **失败怎么办**：读不到、读晚了、读到坏数据，各自走哪条路。
4. **数据面怎么替换**：换一条链路或换一个传输库，要不要改调度器。

vLLM V1 的答案集中在一个类族：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 里的 `KVConnectorBase_V1`，以及它下面按 `kv_role` 和传输后端分化出的连接器。至于「为什么分离」与「论文里的几种变形」，请分别看 [为什么要分离]({{base}}/project/llm-inference/pd-why/) 与 [其他变形]({{base}}/project/llm-inference/pd-variants/)；昇腾上的同一套接口见 [昇腾上的 PD 分离]({{base}}/project/llm-inference/ascend-pd/)。本页只讲：接口长什么样、一个请求怎么走完、三个主流连接器怎么接、两侧怎么配、坏了怎么退。

## 两个对象、两个进程角色

V1 的连接器不是「一个类一份」，而是同一个类在两种 `KVConnectorRole` 下构造两次（`KVConnectorFactory.create_connector`，`vllm/distributed/kv_transfer/kv_connector/factory.py`）：

- **Scheduler 侧连接器**：与调度器同进程。管块级决策——请求这条前缀远端有没有、要分配哪些块、本步的搬运计划是什么、请求结束时块是立刻释放还是延迟释放。
- **Worker 侧连接器**：每个 worker 一份。管真正的搬运——把 KV 显存注册成可搬的段、按计划发起读或写、按层等待或导出、把完成与失败回报给调度器。

两侧不共享内存，只靠两级数据传递：调度器每步调用 `build_connector_meta(scheduler_output)` 产出 `KVConnectorMetadata`；模型 runner 在每个前向之前把它 `bind_connector_metadata(meta)` 绑给 worker。worker 则在 `get_transfer_results(finished_req_ids)` 里回报一个 `KVConnectorTransferResults`（`base.py:109-130`），含 `finished_sending`、`finished_recving`、`failed_recving`、`failed_sync_recving` 与校验和。

{{fig:pd-vllm-lifecycle|连接器两侧职责。左栏调度器决定搬什么、何时释放，右栏 worker 负责数据传输与完成通知。}}

必须实现的抽象方法只有五个（`base.py` 的 `@abstractmethod`）：

| 一侧 | 方法 | 它回答的问题 |
| --- | --- | --- |
| Scheduler | `get_num_new_matched_tokens` | 远端还能供多少 token？是否异步加载？ |
| Scheduler | `update_state_after_alloc` | 块分配完了，要读/写哪些？ |
| Scheduler | `build_connector_meta` | 这一步给 worker 的搬运计划是什么？ |
| Worker | `start_load_kv` / `wait_for_layer_load` | 怎么把 KV 读进分页缓存、什么时候可以读该层？ |
| Worker | `save_kv_layer` / `wait_for_save` | 怎么把算好的 KV 导出去、什么时候同步完？ |

其余是带默认实现的可选钩子：`register_kv_caches`（注册显存）、`on_new_request`（新请求进调度器时的登记）、`request_finished`（结束前最后一次机会）、`update_connector_output`（收到 worker 完成/失败后更新状态）、`take_events`（吐出 KV 缓存事件，供缓存感知路由使用）。`get_num_new_matched_tokens` 的 docstring 写了一个重要的约定：若返回的 token 数可能是 `None`，表示「还没查完，调度器稍后再问」；第二个返回值 `True` 表示异步加载，此时第一个返回值不能是 0。这套约定让连接器可以「查询慢」（例如要问远端引擎），而不阻塞调度器。

## P 侧：算完不算完，块要挂住

### 新请求先被「截尾」

请求落到 P 时，`kv_transfer_params` 里带 `do_remote_decode=True`。`NixlBaseConnectorScheduler.on_new_request` 看到它会先调 `_truncate_request_for_prefill`（`nixl/base_scheduler.py:558-587`）：

- `_num_prefill_backoff_tokens` 返回 0 时不截尾。Mamba 等路径通常留一个词元给 D，多模块 MTP 可能需要留出完整前瞻窗口。若提示词不长于要求的回退量，基本分支返回 0，以免整段被删。开启相应的 Mamba 选项，回退还可能扩大到可复用的状态检查点。
- 这里检查是否确实需要截尾、是否跳过外部 KV。示例代理在向 P 发请求时已经把生成上限设为 1。
- 用 `_p_side_truncated` 标记防重入，避免请求被抢占重排时反复截断。

### 请求结束：延迟释放 + 打包参数

P 完成预填充后，调度器在清理请求时会调用连接器的 `request_finished(request, block_ids)`，返回 `(delay_free_blocks, kv_transfer_params)`。NIXL 拉取模式的实现在 `nixl/pull_scheduler.py:187-291`，几条规则值得记住：

- 只有 `FINISHED_LENGTH_CAPPED` 与 `FINISHED_STOPPED` 才进入延迟释放；被中止的请求不挂块。
- `delay_free_blocks = any(len(group) > 0 for group in block_ids)`：只有真的有块才延迟。
- 返回的 `kv_transfer_params` 包含 `remote_block_ids`、`remote_engine_id`、`remote_request_id`、`remote_host`、`remote_port`、`tp_size`、`dcp_size`、`pp_size`、`remote_num_tokens`、`remote_blocks_expiry_time`、`remote_lease_extension`、`remote_registration_generation` 与 `transfer_mode`。这份 dict 会随 `EngineCoreOutput` 返回给前端（`vllm/v1/core/sched/scheduler.py:3008`）。
- 若 P 侧发生了前缀缓存命中，调度器还会补一个字段 `remote_prefill_cached_tokens`，让 D 能把 P 的命中原样报进 `prompt_tokens_details`，而不是报告自己那边接近 100% 的「传输命中率」（`scheduler.py:2950-2965`）。
- P 默认给待交接的块 30 秒初始租约。D 开始跟踪后，首个心跳可随下一步发出，此后默认约每 5 秒一次。收到心跳的 P 更新本地截止时间，规则是 `max(旧截止, P 处理心跳的时刻 + 20 秒)`。更早到达的心跳不能缩短原租约。

## D 侧：先占块，再等 KV

D 收到带 `do_remote_prefill=True` 和远端字段的请求。拉取调度器扣除本地已算的词元，若差值为正，会返回 `(差值, True)`。分配块后，走异步加载的请求进入 `RequestStatus.WAITING_FOR_REMOTE_KVS`。这个状态有三个特征。

1. **块已分配**：`update_state_after_alloc` 把请求加入 `_reqs_need_recv`，worker 会拿到要读的目标块。
2. **尚不能解码。** 远端加载没有回报完成时，`_can_start_waiting` 不放行。它占着 D 的 KV 块，却没有进入解码运行批次。
3. **加载完成才可继续。** 在成功路径上，`_update_waiting_for_remote_kv` 将可缓存的块交给 KV 管理器。若输入已全部覆盖，通常还会回退最后一个词元，用来产生下一步采样所需的结果。对需要窗口回放的模型，回退长度还取决于加载结果是否已包含所需的窗口。

两个边界都要清理 P 的保留。若 D 已在本地命中，无需加载外部词元，仍可能要发通知让 P 释放块。若 D 侧请求在 `update_state_after_alloc` **之前**就被取消，`do_remote_prefill` 还保持为真，`request_finished` 会向 `_reqs_need_recv` 补一项空块信息，由 worker 通知 P。这与已经发起读操作后的中止不同，后一种情况尤其要关注仍在途的传输。

## 端到端：Proxy 把两段请求串起来

{{fig:pd-vllm-handoff|一次分离请求的时序：Proxy 先给 P 发 `max_tokens=1` 的预填充请求，拿到 `kv_transfer_params` 后带进 D 的请求，D 拉取 KV，并通过 NIXL 通知完成与心跳。}}

以下按开发快照中的 [NIXL 测试代理](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py) 分解一次请求。它的串行次序适用于这段示例，不能当成所有连接器的通用协议。

1. 收到客户端请求，生成 `request_id` 与 `transfer_id`；
2. 给 P 的副本写入 `kv_transfer_params = {do_remote_decode: True, do_remote_prefill: False, remote_*: None, transfer_id}`，设 `stream=False`、`max_tokens=1`（若有 `max_completion_tokens` 也压成 1），并临时剥掉 `stream_options`、`min_tokens`、`min_completion_tokens` 这些 P 用不上的参数；
3. 读取 P 的完整响应（`response.aread()`），取出其中的 `kv_transfer_params`，补上 `transfer_id`；
4. 把这份参数塞进原请求，发给 D，由 D 流式返回。

这个代理读完 P 的非流式响应才给 D 发请求。P 内部产生了一个词元，并不表示用户已经收到。要量 TTFT，必须在最终对外响应的计时边界记录首段。若改成另一个代理，先确认谁负责发首段，再查 KV 交接是否落在首段的关键路径上。

示例用轮询选择实例，无法主动避开繁忙队列或优先命中已有 KV。要验证分离收益，在相同设备预算与负载下比较基线，分别报告排队、TTFT、ITL、失败和达标吞吐。见[容量规划]({{base}}/project/llm-inference/pd-capacity/)。

### D 侧要不要重新分词？

默认情况下 D 会重新渲染模板并分词。`docs/features/disagg_prefill.md` 的「Reusing prefill token ids on decode」给了一个实验特性：给 P 的请求开 `return_token_ids`，把响应里的 `prompt_token_ids` 放进 D 请求的 `kv_transfer_params`，D 就跳过模板与分词（`messages` 仍要带，但不再被分词）。文档同时提醒：如果请求带非文本内容、`echo` 或 `return_prompt_text`，ids 会被忽略；没有连接器的聚合实例默认不再信任转发来的 ids，需要显式 `--enable-prompt-token-ids`；公网网关应当剥掉客户端自带的 `kv_transfer_params`。

## 三个主流连接器怎么接

{{fig:pd-vllm-connectors|连接器家族的搬运方向与底层库：NIXL 与 Mooncake 都有拉/推两种，LMCache 是缓存层入口，MultiConnector 负责组合。}}

### NixlConnector：D 拉是默认，P 推是选项

`NixlConnector` 如今是 `NixlPullConnector` 的兼容别名，`nixl/connector.py` 开头注释写得很清楚。推模式是 `NixlPushConnector`，或在 `NixlConnector` 上加 `kv_connector_extra_config.transfer_mode="push"`（默认 `"pull"`，其它值在构造时报 `ValueError`；显式的 `NixlPullConnector`/`NixlPushConnector` 忽略这个键，见 `docs/design/nixl_kv_push_connector.md`）。

- **拉（pull）**：D 的 worker 在 `start_load_kv` 里用 NIXL READ 从 P 注册的显存读取，读完 `send_notif` 通知 P。调度器用 `finished_recving` 把 D 请求解冻，用 `finished_sending` 释放 P 的块。
- **推（push）**。D 先用 `PUSH_REG` 告知目标缓冲区信息，P 在源数据与目标注册都就绪后执行 WRITE 并通知 D。不要把能由 P 主动写入理解为支持边算每层边传输。
- **握手**。NIXL 侧信道的 `VLLM_NIXL_SIDE_CHANNEL_PORT` 默认 5600，`VLLM_NIXL_SIDE_CHANNEL_HOST` 默认 `localhost`。跨机需配置对端可达的地址，给同机各实例预留不冲突的端口，DP 还要计算对应 rank 偏移。默认兼容性检查包括版本、模型结构与精度、注意力后端、传输方向等。模型修订建议两侧显式固定。
- **布局**。`get_required_kvcache_layout` 在能读到模型配置且非 MLA 时返回 `LBHNC`，MLA 时返回 `None`。若要在两端采用不同布局，查该版本的实验性换序支持并验证实际搬运结果。不应从布局名称单独推出任意 TP 比例都可用。
- **主机缓冲**：平台不被 NIXL 直接支持时，设 `kv_buffer_device="cpu"` 先落主机内存再传（`base_scheduler.py:97-100`、`pull_scheduler.py:127-130`）；设备侧默认是注册显存（`kv_cache_access` 返回 `REGISTERS | EXPORTS_FABRIC`，`connector.py:75-81`）。
- **默认后端**：`backends` 默认 `["UCX"]`（`base_worker.py:632-633`）；可换成 `LIBFABRIC`、`GDS`、`GPUNETIO` 等 NIXL 插件，但取决于 NIXL 怎么编译。
- **弃用**：`kv_role=kv_both` 在 NixlConnector 上启动时会报警告，建议 P 用 `kv_producer`、D 用 `kv_consumer`（`nixl/connector.py:112-118`）。

### MooncakeConnector：默认推，支持逐层

Mooncake 侧有两个连接器，**方向相反、协议不通用**（`docs/features/mooncake_connector_usage.md`）：

- `MooncakeConnector`：推。P 在 D 已注册的内存里直接写（代码路径 `batch_transfer_sync_write`）；元数据在关键路径上只需 D 每对端发一次 KV 布局、每请求发块号与布局 id。
- `MooncakePullConnector`：拉。D 从 P 注册内存读（`batch_transfer_sync_read`）；D 每个对端 worker 拉一次布局并缓存。
- 两者必须在 P 与 D 两侧用同一个名字：混搭会在请求层失败，而不是传错字节。

配置项与默认值以 `mooncake/config.py` 为准：`transfer_mode` 默认 `"request"`（P 算完整段再传），可设 `"layerwise"`（层/块就绪即传），两侧必须一致；`layerwise_transfer_interval` 默认 1；`mooncake_protocol` 默认 `"rdma"`；`transfer_engine` 可选 `te`（经典 Transfer Engine）或 `tent`；worker 池化时 `num_workers` 默认 10。环境变量默认：`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480`、`VLLM_MOONCAKE_CONNECTOR_TIMEOUT=30.0`、`VLLM_MOONCAKE_BOOTSTRAP_PORT=8998`（`vllm/envs.py`）。`kv_lease_duration` 在 Mooncake 下可为 `None`，此时保留时长退回到 `abort_request_timeout`（`mooncake/config.py:104-108` 的 `kv_retention_timeout`）。

**这里必须换代理时序。** 逐层传输要让代理并发向 P、D 提交，P 请求只生成一个词元。P 设 `kv_producer`，D 设 `kv_consumer`。D 提供目标缓冲后，P 才有地方写入。若照搬上面的串行代理，即使 P 很早算完第一层，也无法借用尚未提供的缓冲隐藏传输。

按该快照的使用说明，逐层模式直接使用 `MooncakeConnector`，不能经 `MultiConnector` 组合，也不与 HiSparse 组合。完整的前缀块在满足条件时可提前推送。缺少逐层钩子的融合路径只能等最终前向。**两种模式均要等所需 KV 完成交接后，D 才开始解码。**

### LMCacheConnectorV1：缓存层当入口

`LMCacheConnectorV1` 是一个薄壳（`lmcache_connector.py`）：所有方法转发给 `LMCacheConnectorV1Impl`。默认实现在外部包 `lmcache.integration.vllm.vllm_v1_adapter`；若 `kv_connector_extra_config.use_native=True` 则改用 vLLM 仓库里自带的 `lmcache_integration/vllm_v1_adapter.py`（`lmcache_connector.py:84-114`）。

它的定位与 NIXL/Mooncake 本质不同：**LMCache 是缓存层**——既做本机 CPU/磁盘与远端的 KV 缓存复用，也能在 PD 场景里充当入口。仓库示例 `examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh` 用 NIXL 做底层传输。开了 `use_layerwise` 时要求 PIECEWISE CUDA graph，因为 `wait_for_layer_load` / `save_kv_layer` 的异步同步不会进整图（`lmcache_connector.py:75-81` 的 `requires_piecewise_for_cudagraph`）。另外，当 `cache_config.kv_offloading_backend == "lmcache"` 时，`VllmConfig` 会自动把连接器设成 `LMCacheMPConnector`（多进程模式，KV 放在独立 `lmcache server` 里，`vllm/config/vllm.py:1355-1362`）——这是本地卸载入口，不是 PD 分离，但可以放进 `MultiConnector` 组合。

### 其余连接器与组合

与 PD 相关的还有：`MultiConnector`（按有序子连接器查/存；`load_policy: "range_aware"` 允许按 token 区间分段加载，子连接器继承父 `engine_id`，除非显式覆盖）、`MoRIIOConnector`（仅 ROCm）、`ExampleConnector`（磁盘测试用）、`OffloadingConnector`（显存↔CPU，不是跨机）。选型先问三个问题：谁发起搬运（D 读还是 P 写）、有没有第三层共享存储（Store/LMCache）、P 与 D 是否同构（TP、block size、KV 布局）。启动与握手只能校验部分条件。模型版本、缓存身份与实际交接结果还应由部署方核对。

## 预填充侧与解码侧的配置

{{fig:pd-vllm-config|KVTransferConfig 的字段默认值，以及连接器自己读取的 extra_config 键与环境变量。}}

配置只有一根入口：`--kv-transfer-config '<json>'`，解析成 `KVTransferConfig`（`vllm/config/kv_transfer.py`）。字段与解析规则（开发快照 `15ed2a49`）：

- `kv_connector: None`、`kv_role: None`。`__post_init__` 强制两者成对：一旦设了 `kv_connector` 就必须给 `kv_role`，否则抛 `ValueError`（:149-153）；角色只能是 `kv_producer` / `kv_consumer` / `kv_both`。`is_kv_producer` / `is_kv_consumer` 对 `MultiConnector` 会汇总子连接器的角色（:167-177）。
- `kv_buffer_device` 默认取当前平台 `device_type`（通常 `cuda`）；`kv_port` 默认 14579（NIXL 实际不用它，用侧信道环境变量 5600）；`kv_connector_extra_config: {}`；`kv_connector_module_path: None`（动态加载第三方连接器类）。
- `enable_permute_local_kv: False`、`kv_load_failure_policy: "fail"`、`enable_kv_checksum: False`。
- 连接器自读的 `extra_config` 键——NIXL：`backends`（`["UCX"]`）、`kv_lease_duration`（30）、`kv_recompute_threshold`（64）、`decoder_kv_blocks_ttl`（480）、`bidirectional_kv_xfer`（False）、`transfer_mode`（pull/push）、`mamba_checkpoint_backoff`（False）、`ucx_backend_params`（dict）；Mooncake：`transfer_mode`（request/layerwise）、`layerwise_transfer_interval`（1）、`mooncake_protocol`（rdma）、`num_workers`（10）、`transfer_engine`（te/tent）、`canonical_kv`（False）、`kv_lease_duration`（None）。

!!! hint "两条最容易配错的"
    - `kv_role` 不能省：只写 `kv_connector` 会在启动时报错，这是刻意设计而不是疏忽。
- 按连接器检查兼容矩阵。NIXL 在部分模型上允许异构 TP 和不同块长。Mooncake 要求配对层的逻辑块长与内核块长匹配，部分物理布局可不同，模型身份仍需部署方核对。

## 失败时怎么回退

{{fig:pd-vllm-failure|四类情形的处理：正常读完、D 崩溃、读时租约已过、加载失败或校验不符。}}

这一节是工程上最值钱的部分。把失败分四类看：

1. **D 正常但排队长**。D 调度器收到请求时就开始跟踪，按远端引擎聚合发送心跳。调度循环阻塞、握手延迟或丢失通知都可能让续租来得太晚。挂在代理队列、尚未进入 D 调度器的请求尤其要检查。
2. **D 崩溃或失联**。P 不再收到心跳，会按最后一次有效截止时间处理待发块。若最后一次很早，初始 30 秒租约可能仍然较晚。实际清理时间还受轮询与完成通知影响。双向模式下 D 持有的缓存另有 `decoder_kv_blocks_ttl`，默认 480 秒，不按这套心跳续租。
3. **D 读得太晚**。P 导出 `remote_blocks_expiry_time` 和 `remote_lease_extension`。D 通过时钟偏移换算截止时间，并保守跟踪本地发送的心跳。默认预留 5 秒，缩短初始租约时按 `min(5, lease / 6)` 调整。过晚时拒绝读取，不能因网络操作返回成功就假设仍读到了原请求的数据。
4. **加载失败 / 校验不符**：D 在 `get_transfer_results` 里报 `failed_recving` 或 `failed_sync_recving`。调度器按 `kv_load_failure_policy` 处理（`scheduler.py:4332-4430`）：
   - `"fail"`（默认）：请求带错误结束。注意默认值是「失败」而不是「重算」。
- `"recompute"`。按请求报告异步加载失败时，`_handle_failed_recving` 会将相应等待请求的 `num_computed_tokens` 归零，标记 `has_failed_kv_load`。稍后释放对应块，重试时仍可能命中本地前缀。可明确定位坏块的路径则可保留有效前缀。
   - 同步加载失败更严重：这一 step 的前向已经跑在不完整 KV 上，调度器会把从第一个坏块起的所有块（所有 KV 组）从所有请求里驱逐，受影响请求抢占重算或失败（`_handle_failed_sync_recving`，`scheduler.py:4349-4430`）。
   - `enable_kv_checksum=true` 时 P 计算每块校验和，D 加载后比对；不一致或未能校验的加载走同一策略。文档标注它需要 Triton（CUDA/ROCm/XPU），且前缀缓存命中后首个加载块必须与 P 的块对齐。

两个小开关：
- `kv_recompute_threshold=64`：在 `do_remote_decode` 且带 `remote_block_ids` 的分支（即 P 侧要拉 D 已有块的双向场景），可拉取 token 数低于阈值就返回 `(0, False)`，期望省下小传输的固定开销（`nixl/pull_scheduler.py:85-105`）。
- `remote_num_tokens` 与 `remote_prefill_cached_tokens`：让 D 知道 P 算了多少、命中了多少，并把它报进前端统计。

## 迭代改进点：从 V0 原语到 V1 双角色

`docs/features/disagg_prefill.md` 的「Development」一节还留着 V0 时代的三个原语：Connector、LookupBuffer（`insert` / `drop_select`，像 SQL 的查删）、Pipe（`send_tensor` / `recv_tensor`）。此开发快照的 `vllm/distributed/kv_transfer/` 已经没有这条路径，实现全在 `kv_connector/v1/`，以「Scheduler 侧 + Worker 侧」双对象划分——文档这一节属于历史遗留的滞后描述。按「前一版的问题 → 这一版的改法」整理：

| 前一版的问题 | 这一版的改法 | 源码落点 |
| --- | --- | --- |
| 「传什么」与「怎么传」混在 LookupBuffer/Pipe 里 | 调度器侧出块级搬运计划，worker 侧做内核层搬运，换连接器不改调度器 | `base.py` 双角色接口、`factory.py` |
| 单超时 480 秒：D 死了占 8 分钟，改短又误杀排队请求 | 初始 30 秒，心跳考虑新旧截止的较大值 | `nixl/base_scheduler.py:86-92`、`nixl_kv_cache_lease.md` |
| 读已回收块静默成功，坏数据晚一步才现形 | 导出 `remote_blocks_expiry_time`，D 侧换算后临近到期拒绝读 | `pull_scheduler.py`、`pull_worker.py:_is_remote_read_expired` |
| 只能整段传，搬运全串在 P 计算之后 | 逐层钩子 `save_kv_layer` / `wait_for_layer_load`，Mooncake 加 layerwise | `base.py:475-511`、Mooncake mode comparison |
| `kv_role=kv_both` 让双向拓扑含义不清 | NIXL 弃用警告，显式分 producer/consumer；多轮复用另开 `bidirectional_kv_xfer` | `nixl/connector.py:112-118`、`base_scheduler.py:184` |
| MultiConnector 只能单源加载 | `range_aware` 按 token 区间拼接多个连接器 | `docs/features/disagg_prefill.md` |

## 算一笔租约时间线

实验只验证租约截止的更新规则。假设 P 在 0 秒挂起块，初始截止 30 秒。把心跳时间表分成两列。第一列是在 D 时钟上发送的时刻，第二列是在 P 时钟上处理的时刻。为方便复算，假设已对齐两个时钟。P 只更新仍在待发表中的请求。D 则在发送时保留安全余量，算出一个本地可用期限。

```python
def trace(events):
    p_deadline = d_deadline = 30
    margin, extension = 5, 20
    for sent, handled in events:
        if sent + margin <= d_deadline:
            d_deadline = max(d_deadline, sent + extension)
        # 本例假定 P 总会在原到期时立即清理，实际取决于轮询。
        if handled < p_deadline:
            p_deadline = max(p_deadline, handled + extension)
        print("发送、处理、P 截止、D 估计", sent, handled, p_deadline, d_deadline)
    return p_deadline, d_deadline

assert trace([(0,0), (5,5), (10,10), (15,15), (20,21)]) == (41,40)
assert trace([(0,0), (5,5)]) == (30,30)
assert trace([(26,27)]) == (47,30)
```

```output
发送、处理、P 截止、D 估计 0 0 30 30
发送、处理、P 截止、D 估计 5 5 30 30
发送、处理、P 截止、D 估计 10 10 30 30
发送、处理、P 截止、D 估计 15 15 35 35
发送、处理、P 截止、D 估计 20 21 41 40
发送、处理、P 截止、D 估计 0 0 30 30
发送、处理、P 截止、D 估计 5 5 30 30
发送、处理、P 截止、D 估计 26 27 47 30
```

- 前三次心跳没有推迟 30 秒的初始截止。若 D 在第 5 秒崩溃，最后心跳之后还有 25 秒才到期，不能简单加 20 秒。
- 第 20 秒发送的心跳在第 21 秒才被处理。P 的实际截止为 41 秒，D 本地只按 40 秒看待。安全余量还要另留。
- 最后一组是独立请求。D 到第 26 秒才发心跳，已经进入 5 秒余量区。即使 P 在第 27 秒成功延长了租约，D 仍不能仅凭自己发出了心跳就假定可继续读取。这个反例在复核快照的 `_handle_heartbeat` 与 `_record_heartbeat_sent` 时最值得检查。

在目标部署上要分别记录调度器入队、心跳发送、P 收到、读开始和完成通知。把两端日志按请求 ID 配对，先转换时钟域再做差。仅凭日志顺序不能证明续租成功。

## 常见误区

1. **漏配 `kv_role`。** 配置了连接器时明确给出角色。NIXL 建议固定生产者与消费者，不能据此推断其他连接器也弃用了 `kv_both`。
2. **以为开了 PD 吞吐就上去。** 解耦 TTFT 与 ITL 只是调节手段，还得计入传输和资源池失衡。
3. **把示例代理当生产路由。** 除了选择实例，还要确认提交顺序、预留槽位和故障摘除。
4. **只核对两端服务名。** 还要固定权重版本、缓存精度、传输协议与实际后端，再按兼容矩阵检查异构分片。
5. **忘记 D 侧 waiting 也占块**：`WAITING_FOR_REMOTE_KVS` 的请求已经预分配了 D 的 KV 块，只是不参与调度；D 排队多时显存会提前被吃掉。
6. **以为开了校验和只有好处**：需要 Triton、两侧都要开、前缀命中的首块要完全对齐，且失败策略默认仍是 `fail`。

## 接到下一页

连接器解决了「谁在什么时候搬哪些块」；下一层问题是「这些块到底有多大、要搬多久、走哪条链路、能不能和计算重叠」。这些内容在 [KV 传输：RDMA、NIXL、传输引擎与拓扑]({{base}}/project/llm-inference/pd-transport/) 展开；P 与 D 的数量配比、排队与故障恢复在 [容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)；如果还没决定要不要分离，先看 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 与 [为什么要分离]({{base}}/project/llm-inference/pd-why/)。
