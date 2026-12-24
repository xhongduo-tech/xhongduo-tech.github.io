---
title: vLLM 的 PD 实现：连接器家族
summary: 分离后的交接全落在 KVConnectorBase_V1 上：调度器侧决定搬哪些块、何时释放，worker 侧决定怎么搬。NIXL（默认 D 拉、可选 P 推）、Mooncake（默认整段推、可逐层）、LMCache 各走一条路；默认加载失败策略是让请求失败，租约与心跳决定 P 的块多久被回收。
points:
  - 分离连接器的抽象与生命周期
  - NixlConnector、MooncakeConnector、LMCache 各自怎么接
  - 预填充侧与解码侧的配置
  - 端到端请求怎样串起来
src: "[vLLM 分离式预填充文档](https://github.com/vllm-project/vllm/blob/main/docs/features/disagg_prefill.md) · [NIXL Connector 使用指南](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md) · [Mooncake Connector 使用指南](https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md) · [KVConnectorBase_V1 源码](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [KVTransferConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/kv_transfer.py) · [NIXL 缓存租约设计](https://github.com/vllm-project/vllm/blob/main/docs/design/nixl_kv_cache_lease.md) · [NIXL 仓库](https://github.com/ai-dynamo/nixl) · [Mooncake 仓库](https://github.com/kvcache-ai/Mooncake)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/ascend-pd, llm-inference/pd-capacity, llm-inference/pd-transport, llm-inference/pd-why, llm-inference/scheduler, llm-inference/pd-alternatives, llm-inference/pd-variants]
tags: [PD 分离, vLLM, KV 连接器, NIXL, Mooncake, LMCache]
---

## 一次交接，四个问题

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

{{fig:pd-vllm-lifecycle|连接器的两侧职责：调度器侧决定「搬什么、何时释放」，worker 侧决定「怎么搬」；右边第六项对应 P 与 D 各自的 `request_finished` 行为。}}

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

- 按 `_num_prefill_backoff_tokens` 截掉提示词尾部（Mamba 模型留 1 个 token，多模块 MTP 留整个草稿前瞻窗口），这样 D 会自己重算尾段，保证 SSM 状态与草稿边界对齐；
- 把 `request.max_tokens` 置 1——P 只要跨过采样边界，不生成第二 token 浪费算力；
- 用 `_p_side_truncated` 标记防重入，避免请求被抢占重排时反复截断。

### 请求结束：延迟释放 + 打包参数

P 完成预填充后，调度器在清理请求时会调用连接器的 `request_finished(request, block_ids)`，返回 `(delay_free_blocks, kv_transfer_params)`。NIXL 拉取模式的实现在 `nixl/pull_scheduler.py:187-291`，几条规则值得记住：

- 只有 `FINISHED_LENGTH_CAPPED` 与 `FINISHED_STOPPED` 才进入延迟释放；被中止的请求不挂块。
- `delay_free_blocks = any(len(group) > 0 for group in block_ids)`：只有真的有块才延迟。
- 返回的 `kv_transfer_params` 包含 `remote_block_ids`、`remote_engine_id`、`remote_request_id`、`remote_host`、`remote_port`、`tp_size`、`dcp_size`、`pp_size`、`remote_num_tokens`、`remote_blocks_expiry_time`、`remote_lease_extension`、`remote_registration_generation` 与 `transfer_mode`。这份 dict 会随 `EngineCoreOutput` 返回给前端（`vllm/v1/core/sched/scheduler.py:3008`）。
- 若 P 侧发生了前缀缓存命中，调度器还会补一个字段 `remote_prefill_cached_tokens`，让 D 能把 P 的命中原样报进 `prompt_tokens_details`，而不是报告自己那边接近 100% 的「传输命中率」（`scheduler.py:2950-2965`）。
- 块的保命靠**租约**：`kv_lease_duration` 默认 30 秒（`nixl/base_scheduler.py:86-92`）。D 在排队或搬运期间发心跳续租，间隔 `lease // 6`（默认 5 秒），每次续到 `发送时刻 + 2/3 × lease`（默认 +20 秒）。过期则 P 的 `_reqs_need_send` 到期回收。

## D 侧：先占块，再等 KV

D 收到的请求带 `do_remote_prefill=True` 与一整包远端字段。`NixlPullConnectorScheduler.get_num_new_matched_tokens`（`nixl/pull_scheduler.py:37-108`）会返回 `(远端 token 数 − 本地已算数, True)`；调度器分配块后，请求进入 `RequestStatus.WAITING_FOR_REMOTE_KVS`（`scheduler.py:1760`）。这个状态下的请求有三个特征：

1. **块已分配**：`update_state_after_alloc` 把请求加入 `_reqs_need_recv`，worker 会拿到要读的目标块。
2. **不参与调度**：`_handle_blocked_waiting_request` 见它还没出现在 `finished_recving_kv_req_ids` 里就直接返回 False（`scheduler.py:4192-4207`）。所以它占着 D 的 KV 块，却不占 running 批的名额。
3. **到齐后才解冻**：worker 的 `start_load_kv` 把远端块读进这些块，`get_transfer_results` 回报 `finished_recving`，调度器在 `_update_waiting_for_remote_kv` 里调用 `kv_cache_manager.cache_blocks(request, request.num_computed_tokens)` 把块号记入 D 的前缀缓存，再把请求移回 `WAITING`（`scheduler.py:4135-4178`）。最后一行还会把 `num_computed_tokens` 减到 `num_tokens - 1`（或按 SWA bounded replay 回退），保证下一个 token 能被采样。

一个容易忽略的边界：如果本地前缀缓存已经全部命中（`num_external_tokens == 0`），请求不会被挂起（`pull_scheduler.py:169-173` 的注释），但 worker 仍会发一次通知让 P 释放块——否则 P 的块要白占到租约过期。`WAITING_FOR_REMOTE_KVS` 的请求若被中止，`request_finished` 也会补一个空的 `_reqs_need_recv`，让 worker 去通知 P 释放（`pull_scheduler.py:212-222`）。这些都是「块生命周期」上的补丁，说明分离后最难写的不是搬运本身，而是谁在什么时候释放。

## 端到端：Proxy 把两段请求串起来

{{fig:pd-vllm-handoff|一次分离请求的时序：Proxy 先给 P 发 `max_tokens=1` 的预填充请求，拿到 `kv_transfer_params` 后带进 D 的请求；D 拉取（或 P 推送）KV，并通过 NIXL 通知完成与心跳。}}

vLLM 仓库不自带生产路由器，只给了示例代理。最值得读的是 `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py:153-200`，它把一次请求拆成两段：

1. 收到客户端请求，生成 `request_id` 与 `transfer_id`；
2. 给 P 的副本写入 `kv_transfer_params = {do_remote_decode: True, do_remote_prefill: False, remote_*: None, transfer_id}`，设 `stream=False`、`max_tokens=1`（若有 `max_completion_tokens` 也压成 1），并临时剥掉 `stream_options`、`min_tokens`、`min_completion_tokens` 这些 P 用不上的参数；
3. 读取 P 的完整响应（`response.aread()`），取出其中的 `kv_transfer_params`，补上 `transfer_id`；
4. 把这份参数塞进原请求，发给 D，由 D 流式返回。

`examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py` 的做法更朴素：对 P 只发 `max_tokens=1` 的副本，然后对 D 发原请求，靠 D 侧看到 P 返回的参数完成拉取。两个示例都是 `itertools.cycle` 的轮询选实例——这解释了为什么生产部署必须另配 PD 感知的路由（见 [容量规划]({{base}}/project/llm-inference/pd-capacity/)）。

为什么所有示例都给 P 发 `max_tokens=1`？一是因为至少要生成 1 个 token 才会触发 `request_finished` 与参数打包；二是 P 多生成一个 token 都是浪费算力。官方文档 `docs/features/disagg_prefill.md` 还有一条明确口径：**分离式预填充本身不提高吞吐**，它买的是 TTFT 与 ITL 可以分别调、尾部 ITL 可控。

### D 侧要不要重新分词？

默认情况下 D 会重新渲染模板并分词。`docs/features/disagg_prefill.md` 的「Reusing prefill token ids on decode」给了一个实验特性：给 P 的请求开 `return_token_ids`，把响应里的 `prompt_token_ids` 放进 D 请求的 `kv_transfer_params`，D 就跳过模板与分词（`messages` 仍要带，但不再被分词）。文档同时提醒：如果请求带非文本内容、`echo` 或 `return_prompt_text`，ids 会被忽略；没有连接器的聚合实例默认不再信任转发来的 ids，需要显式 `--enable-prompt-token-ids`；公网网关应当剥掉客户端自带的 `kv_transfer_params`。

## 三个主流连接器怎么接

{{fig:pd-vllm-connectors|连接器家族的搬运方向与底层库：NIXL 与 Mooncake 都有拉/推两种，LMCache 是缓存层入口，MultiConnector 负责组合。}}

### NixlConnector：D 拉是默认，P 推是选项

`NixlConnector` 如今是 `NixlPullConnector` 的兼容别名，`nixl/connector.py` 开头注释写得很清楚。推模式是 `NixlPushConnector`，或在 `NixlConnector` 上加 `kv_connector_extra_config.transfer_mode="push"`（默认 `"pull"`，其它值在构造时报 `ValueError`；显式的 `NixlPullConnector`/`NixlPushConnector` 忽略这个键，见 `docs/design/nixl_kv_push_connector.md`）。

- **拉（pull）**：D 的 worker 在 `start_load_kv` 里用 NIXL READ 从 P 注册的显存读取，读完 `send_notif` 通知 P。调度器用 `finished_recving` 把 D 请求解冻，用 `finished_sending` 释放 P 的块。
- **推（push）**：D 先把自己的目标块与布局注册给 P（`PUSH_REG` 通知），P 算完（或逐层）后直接 WRITE 到 D 的注册内存，完成后再发通知。设计文档里有一条关键保障：缓冲在传输进行中不会被复用；若对端段关闭会等到 `shutdown` 才真正关闭，避免影响并发中的其他传输。
- **握手**：`VLLM_NIXL_SIDE_CHANNEL_PORT`（默认 5600）与 `VLLM_NIXL_SIDE_CHANNEL_HOST`（默认 `localhost`）；TP/DP 时端口按 `base + dp_rank` 递增，同一台机每个 worker 要唯一，不同主机可以同端口。握手元数据里带 KV 兼容性哈希（布局、block size、KV dtype、注意力后端、transfer mode 等，`nixl/base_worker.py:1542-1546`）。
- **布局**：非 MLA 模型要求 `LBHNC`（layer-block-head-num_blocks-head_dim）以便获得更好的传输性能，MLA 返回 `None` 走默认（`nixl/connector.py:183-190`）。`enable_permute_local_kv`（默认 False）用于本机把 `LBNHC` 换序成 `LBHNC`，支持 P/D 的 TP 比例大于 1。
- **主机缓冲**：平台不被 NIXL 直接支持时，设 `kv_buffer_device="cpu"` 先落主机内存再传（`base_scheduler.py:97-100`、`pull_scheduler.py:127-130`）；设备侧默认是注册显存（`kv_cache_access` 返回 `REGISTERS | EXPORTS_FABRIC`，`connector.py:75-81`）。
- **默认后端**：`backends` 默认 `["UCX"]`（`base_worker.py:632-633`）；可换成 `LIBFABRIC`、`GDS`、`GPUNETIO` 等 NIXL 插件，但取决于 NIXL 怎么编译。
- **弃用**：`kv_role=kv_both` 在 NixlConnector 上启动时会报警告，建议 P 用 `kv_producer`、D 用 `kv_consumer`（`nixl/connector.py:112-118`）。

### MooncakeConnector：默认推，支持逐层

Mooncake 侧有两个连接器，**方向相反、协议不通用**（`docs/features/mooncake_connector_usage.md`）：

- `MooncakeConnector`：推。P 在 D 已注册的内存里直接写（代码路径 `batch_transfer_sync_write`）；元数据在关键路径上只需 D 每对端发一次 KV 布局、每请求发块号与布局 id。
- `MooncakePullConnector`：拉。D 从 P 注册内存读（`batch_transfer_sync_read`）；D 每个对端 worker 拉一次布局并缓存。
- 两者必须在 P 与 D 两侧用同一个名字：混搭会在请求层失败，而不是传错字节。

配置项与默认值以 `mooncake/config.py` 为准：`transfer_mode` 默认 `"request"`（P 算完整段再传），可设 `"layerwise"`（层/块就绪即传），两侧必须一致；`layerwise_transfer_interval` 默认 1；`mooncake_protocol` 默认 `"rdma"`；`transfer_engine` 可选 `te`（经典 Transfer Engine）或 `tent`；worker 池化时 `num_workers` 默认 10。环境变量默认：`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480`、`VLLM_MOONCAKE_CONNECTOR_TIMEOUT=30.0`、`VLLM_MOONCAKE_BOOTSTRAP_PORT=8998`（`vllm/envs.py`）。`kv_lease_duration` 在 Mooncake 下可为 `None`，此时保留时长退回到 `abort_request_timeout`（`mooncake/config.py:104-108` 的 `kv_retention_timeout`）。

逐层模式有几条硬约束（使用指南「Layerwise limits」与「Mode comparison」）：P 固定 `kv_producer`、D 固定 `kv_consumer`；某些融合注意力路径（如 AMD 上的 DeepSeek V3.2 / MiniMax M3）还没有逐层钩子，剩余 KV 只能等最后一次 prefill 前向；每步开始 P 可以先把已完整的前缀块推给 D（只要 D 已提供目标缓冲），未完整的块等层算完；文档写明两种模式下 **D 都要等所需 KV 全部传完才开始解码**——逐层传省的是「传输与 P 计算的串行时间」，不是让 D 提前算。`canonical_kv=true` 是「声明所有块都是规范 KV」的开关，只在 P/D 同版本、同 KV cache dtype、同 block size、同注意力配置时才能开，因为 Mooncake 逐字节复制、无法替你校验。

### LMCacheConnectorV1：缓存层当入口

`LMCacheConnectorV1` 是一个薄壳（`lmcache_connector.py`）：所有方法转发给 `LMCacheConnectorV1Impl`。默认实现在外部包 `lmcache.integration.vllm.vllm_v1_adapter`；若 `kv_connector_extra_config.use_native=True` 则改用 vLLM 仓库里自带的 `lmcache_integration/vllm_v1_adapter.py`（`lmcache_connector.py:84-114`）。

它的定位与 NIXL/Mooncake 本质不同：**LMCache 是缓存层**——既做本机 CPU/磁盘与远端的 KV 缓存复用，也能在 PD 场景里充当入口。仓库示例 `examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh` 用 NIXL 做底层传输。开了 `use_layerwise` 时要求 PIECEWISE CUDA graph，因为 `wait_for_layer_load` / `save_kv_layer` 的异步同步不会进整图（`lmcache_connector.py:75-81` 的 `requires_piecewise_for_cudagraph`）。另外，当 `cache_config.kv_offloading_backend == "lmcache"` 时，`VllmConfig` 会自动把连接器设成 `LMCacheMPConnector`（多进程模式，KV 放在独立 `lmcache server` 里，`vllm/config/vllm.py:1355-1362`）——这是本地卸载入口，不是 PD 分离，但可以放进 `MultiConnector` 组合。

### 其余连接器与组合

`docs/features/disagg_prefill.md` 当前列出 9 类连接器。与 PD 相关的还有：`MultiConnector`（按有序子连接器查/存；`load_policy: "range_aware"` 允许按 token 区间分段加载，子连接器继承父 `engine_id`，除非显式覆盖）、`MoRIIOConnector`（仅 ROCm）、`ExampleConnector`（磁盘测试用）、`OffloadingConnector`（显存↔CPU，不是跨机）。选型先问三个问题：谁发起搬运（D 读还是 P 写）、有没有第三层共享存储（Store/LMCache）、P 与 D 是否同构（TP、block size、KV 布局）。任何一个不满足，连接器往往在启动或握手期就报错，而不是静默降级——这是好事。

## 预填充侧与解码侧的配置

{{fig:pd-vllm-config|KVTransferConfig 的字段默认值，以及连接器自己读取的 extra_config 键与环境变量。}}

配置只有一根入口：`--kv-transfer-config '<json>'`，解析成 `KVTransferConfig`（`vllm/config/kv_transfer.py`）。字段与解析规则（2026-12 main）：

- `kv_connector: None`、`kv_role: None`。`__post_init__` 强制两者成对：一旦设了 `kv_connector` 就必须给 `kv_role`，否则抛 `ValueError`（:149-153）；角色只能是 `kv_producer` / `kv_consumer` / `kv_both`。`is_kv_producer` / `is_kv_consumer` 对 `MultiConnector` 会汇总子连接器的角色（:167-177）。
- `kv_buffer_device` 默认取当前平台 `device_type`（通常 `cuda`）；`kv_port` 默认 14579（NIXL 实际不用它，用侧信道环境变量 5600）；`kv_connector_extra_config: {}`；`kv_connector_module_path: None`（动态加载第三方连接器类）。
- `enable_permute_local_kv: False`、`kv_load_failure_policy: "fail"`、`enable_kv_checksum: False`。
- 连接器自读的 `extra_config` 键——NIXL：`backends`（`["UCX"]`）、`kv_lease_duration`（30）、`kv_recompute_threshold`（64）、`decoder_kv_blocks_ttl`（480）、`bidirectional_kv_xfer`（False）、`transfer_mode`（pull/push）、`mamba_checkpoint_backoff`（False）、`ucx_backend_params`（dict）；Mooncake：`transfer_mode`（request/layerwise）、`layerwise_transfer_interval`（1）、`mooncake_protocol`（rdma）、`num_workers`（10）、`transfer_engine`（te/tent）、`canonical_kv`（False）、`kv_lease_duration`（None）。

!!! hint "两条最容易配错的"
    - `kv_role` 不能省：只写 `kv_connector` 会在启动时报错，这是刻意设计而不是疏忽。
    - P 与 D 必须同 vLLM 版本、同 KV cache dtype、同 block size、同注意力配置；`canonical_kv` 不会替你校验，它只是你给注意后端的声明。

## 失败时怎么回退

{{fig:pd-vllm-failure|四类情形的处理：正常读完、D 崩溃、读时租约已过、加载失败或校验不符。}}

这一节是工程上最值钱的部分。把失败分四类看：

1. **D 正常但排队长**：只要请求进了 D 的调度器，`on_new_request` 就把它登记进心跳表；D 每 `lease // 6` 秒发一次批量心跳，把租约续到 `now + 2/3 × lease`（`docs/design/nixl_kv_cache_lease.md`）。所以排队再久块也不会掉。一个心跳消息按 `remote_engine_id` 合并，续的是该 P 上这个 D 的全部请求。
2. **D 崩溃 / 失联**：心跳停止，最后心跳后约 20 秒租约过期，P 回收块。设计文档把动机说得很直白：旧版用单一 480 秒超时兜底，D 一死 P 要抱着几 GB 死块等 8 分钟，期间前缀缓存容量下降；但单纯把超时改短又会在排队高峰误杀正常请求——所以改成「短初始租约 + 心跳续期」。
3. **D 读得太晚**：P 在 `kv_transfer_params` 里导出 `remote_blocks_expiry_time`（P 的 `perf_counter` 时钟域）与 `remote_lease_extension`；D 在握手时测出时钟偏移，读之前先换算截止时间，临近到期就**拒绝读取**，日志报 "Potentially invalid KV blocks"。否则 NIXL 读已回收的块会「成功」拿到别的请求的 KV，表现为输出错乱或 NaN logits。安全余量默认 5 秒（租约短于 30 秒时用 `lease//6`）。
4. **加载失败 / 校验不符**：D 在 `get_transfer_results` 里报 `failed_recving` 或 `failed_sync_recving`。调度器按 `kv_load_failure_policy` 处理（`scheduler.py:4332-4430`）：
   - `"fail"`（默认）：请求带错误结束。注意默认值是「失败」而不是「重算」。
   - `"recompute"`：把失败块从缓存驱逐、`num_computed_tokens` 归零、标记 `has_failed_kv_load`、重新排队整体重算（`_handle_failed_recving`，`scheduler.py:4332-4347`）。
   - 同步加载失败更严重：这一 step 的前向已经跑在不完整 KV 上，调度器会把从第一个坏块起的所有块（所有 KV 组）从所有请求里驱逐，受影响请求抢占重算或失败（`_handle_failed_sync_recving`，`scheduler.py:4349-4430`）。
   - `enable_kv_checksum=true` 时 P 计算每块校验和，D 加载后比对；不一致或未能校验的加载走同一策略。文档标注它需要 Triton（CUDA/ROCm/XPU），且前缀缓存命中后首个加载块必须与 P 的块对齐。

两个小开关：
- `kv_recompute_threshold=64`：在 `do_remote_decode` 且带 `remote_block_ids` 的分支（即 P 侧要拉 D 已有块的双向场景），可拉取 token 数低于阈值就返回 `(0, False)`，本地重算比握手+搬运便宜（`nixl/pull_scheduler.py:85-105`）。
- `remote_num_tokens` 与 `remote_prefill_cached_tokens`：让 D 知道 P 算了多少、命中了多少，并把它报进前端统计。

## 迭代改进点：从 V0 原语到 V1 双角色

`docs/features/disagg_prefill.md` 的「Development」一节还留着 V0 时代的三个原语：Connector、LookupBuffer（`insert` / `drop_select`，像 SQL 的查删）、Pipe（`send_tensor` / `recv_tensor`）。当前 main 的 `vllm/distributed/kv_transfer/` 已经没有这条路径，实现全在 `kv_connector/v1/`，以「Scheduler 侧 + Worker 侧」双对象划分——文档这一节属于历史遗留的滞后描述。按「前一版的问题 → 这一版的改法」整理：

| 前一版的问题 | 这一版的改法 | 源码落点 |
| --- | --- | --- |
| 「传什么」与「怎么传」混在 LookupBuffer/Pipe 里 | 调度器侧出块级搬运计划，worker 侧做内核层搬运，换连接器不改调度器 | `base.py` 双角色接口、`factory.py` |
| 单超时 480 秒：D 死了占 8 分钟，改短又误杀排队请求 | 短租约 30 秒 + 心跳 5 秒续 20 秒 | `nixl/base_scheduler.py:86-92`、`nixl_kv_cache_lease.md` |
| 读已回收块静默成功，坏数据晚一步才现形 | 导出 `remote_blocks_expiry_time`，D 侧换算后临近到期拒绝读 | `pull_scheduler.py`、`pull_worker.py:_is_remote_read_expired` |
| 只能整段传，搬运全串在 P 计算之后 | 逐层钩子 `save_kv_layer` / `wait_for_layer_load`，Mooncake 加 layerwise | `base.py:475-511`、Mooncake mode comparison |
| `kv_role=kv_both` 让双向拓扑含义不清 | NIXL 弃用警告，显式分 producer/consumer；多轮复用另开 `bidirectional_kv_xfer` | `nixl/connector.py:112-118`、`base_scheduler.py:184` |
| MultiConnector 只能单源加载 | `range_aware` 按 token 区间拼接多个连接器 | `docs/features/disagg_prefill.md` |

## 算一笔租约时间线

把默认参数代进去，看清「租约 + 心跳」到底给了 D 多少时间：

```python
lease = 30
interval = lease // 6      # 默认 5 s
ext = lease * 2 // 3       # 默认 20 s
print(f"租约 {lease} s，心跳间隔 {interval} s，每次续 {ext} s")

deadline = lease
trace = []
for k in range(0, 100, interval):
    if k > deadline:
        break
    deadline = k + ext
    trace.append((k, deadline))
for k, d in trace[:5]:
    print(f"心跳 t={k:>2}s → 租约截止 {d} s")

last_hb = 10
print(f"D 在 t={last_hb}s 发出最后一次心跳（截止 {last_hb + ext} s），随后崩溃")
print(f"→ P 约在 t={last_hb + ext} s 之后回收块；旧版单超时要等 480 s")
```

```output
租约 30 s，心跳间隔 5 s，每次续 20 s
心跳 t= 0s → 租约截止 20 s
心跳 t= 5s → 租约截止 25 s
心跳 t=10s → 租约截止 30 s
心跳 t=15s → 租约截止 35 s
心跳 t=20s → 租约截止 40 s
D 在 t=10s 发出最后一次心跳（截止 30 s），随后崩溃
→ P 约在 t=30 s 之后回收块；旧版单超时要等 480 s
```

读这张时间线注意两件事：第一，续租是「续到发送时刻 + 20 s」而不是在原截止时间上累加，所以只要心跳间隔 5 秒远小于 20 秒，租约就不会断；第二，心跳是在**前向循环**里发的，不是独立线程，长前向会推迟心跳——文档说默认参数下（间隔约 5 s、续期约 20 s）相对典型前向仍有一个量级余量，但如果你把 `kv_lease_duration` 调得很小，就要重新核对这条余量。

## 常见误区

1. **以为 `kv_role` 可省**：不会，`__post_init__` 直接报错。P 写 `kv_producer`、D 写 `kv_consumer`；别再用 `kv_both`。
2. **以为开了 PD 吞吐就上去**：官方文档明说不提高吞吐；它解决的是 TTFT/ITL 解耦与尾部 ITL 可控。吞吐要靠批处理、分块预填充与并行策略。
3. **把示例代理当生产路由**：两个示例都是轮询，没有队列深度与 KV 命中信息。D 的选择顺序、预留槽位与故障摘除都得自己补。
4. **以为 P 与 D 可以不同配置**：dtype、block size、KV 布局、注意力后端都要一致；`canonical_kv` 只是声明。
5. **忘记 D 侧 waiting 也占块**：`WAITING_FOR_REMOTE_KVS` 的请求已经预分配了 D 的 KV 块，只是不参与调度；D 排队多时显存会提前被吃掉。
6. **以为开了校验和只有好处**：需要 Triton、两侧都要开、前缀命中的首块要完全对齐，且失败策略默认仍是 `fail`。

## 接到下一页

连接器解决了「谁在什么时候搬哪些块」；下一层问题是「这些块到底有多大、要搬多久、走哪条链路、能不能和计算重叠」。这些内容在 [KV 传输：RDMA、NIXL、传输引擎与拓扑]({{base}}/project/llm-inference/pd-transport/) 展开；P 与 D 的数量配比、排队与故障恢复在 [容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)；如果还没决定要不要分离，先看 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 与 [为什么要分离]({{base}}/project/llm-inference/pd-why/)。
