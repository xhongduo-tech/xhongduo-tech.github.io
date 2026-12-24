---
title: 昇腾上的 PD 分离与 KV 传输
summary: 昇腾的 PD 分离不发明新协议，而是复用 vLLM 的 KVConnector 生命周期，再把「怎么搬」换成 Mooncake 传输引擎 + Ascend Direct（ADXL）——机内走 HCCS，跨机走 RoCE，超节点走灵衢。拉取与逐层推送两条时序各有失败模式；KV 池化与 KVPP 则把 KV 变成可复用、可分层存放的资源。
points:
  - 昇腾集群里的 KV 传输通道
  - 与 Mooncake 传输引擎的配合
  - 分离部署的拓扑与配置
src: "[vllm-ascend PD 设计文档](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/disaggregated_prefill.html) · [PD 分离单机教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/pd_disaggregation_mooncake_single_node.html) · [KV Cache Pool 指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/kv_cache_pool_ascend_store.html) · [Mooncake Ascend Direct Transport](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/ascend-servers, llm-inference/pd-transport, llm-inference/pd-why, llm-inference/vllm-ascend-arch, llm-inference/pd-vllm, llm-inference/pd-variants]
tags: [昇腾, PD 分离, Mooncake, KV 传输, HCCS, RoCE, AscendStore]
---

## 场景：TTFT 与 TPOT 在同一个实例里打架

把预填充和解码放在同一个昇腾实例里，会一直处在两难里：长提示词来了，如果不做分块，解码的每一步都要等它把 8000 个 token 吃完，TPOT 冒一个尖峰；做分块，块太小则预填充算得慢，TTFT 又难看。官方的思考方式与 GPU 侧一致（调整 P 与 D 的并行策略与实例数，见 `docs/source/developer_guide/Design_Documents/disaggregated_prefill.md`），但昇腾的**物理条件**与 GPU 不同：机内 8 卡是 HCCS 全互联（双向 392 GB/s，A3 到 784 GB/s），机间是 200/400GE 的 RoCE（25/50 GB/s 一档），而超节点（900 A3 的 384 卡、950 的 1024 卡）把 scale-up 域做到机柜级。这三个档位决定了「KV 放在哪、要不要跨机搬」。

先给 KV 的体量一个数：7B GQA 模型（32 层、8 个 KV 头、头维 128、FP16）每 token 的 KV 是 128 KiB，4096 token 就是 512 MiB。这条数字是后面所有判断的尺子。

## 两类路径：D 拉，还是 P 逐层推

{{fig:ascend-pd-pull|拉取（MooncakeConnectorV1）：P 只做预填充并挂住 KV，Proxy 把请求转给 D，D 先把块预分配好、再拉 KV、再到齐后通知 P 释放。}}

**拉取（MooncakeConnectorV1）**的时序能对上源码与设计文档的六步：

1. Proxy 把请求转给 P，`kv_transfer_params` 里带 `do_remote_decode=True`、`max_completion_tokens=1`、`min_tokens=1`（只要预填充，不要生成）。
2. P 预填充结束，调度器的 `update_from_output` 调到连接器的 `request_finished`——**把 KV 释放推迟**，并在返回里带上出 `remote_block_ids` 等元数据。
3. Proxy 拿到元数据，选一个 D，把请求连同 `do_remote_prefill=True` 一起转过去。
4. D 的调度器把请求标成 `RequestStatus.WAITING_FOR_REMOTE_KVS`，先预分配 KV 块，调 `kv_connector_no_forward` 去拉远程 KV。
5. KV 到齐，通知 P 释放，然后 D 开始解码。

**逐层推（MooncakeLayerwiseConnector / V2 + `use_layerwise`）**反过来：

{{fig:ascend-pd-push|逐层推送：Proxy 先把请求发给 D（带 metaserver 地址），D 向 metaserver 要 KV，metaserver 挑一个 P，P 每算完一层就推一层，全部推完通知 D 开始解码。}}

1. Proxy 只发给 D，带 `do_remote_prefill=True` 与 `metaserver` 地址。
2. D 标 `WAITING_FOR_REMOTE_KVS`、预分配，然后向 metaserver 发请求并等。
3. metaserver 选 P，把请求转给 P（带 `do_remote_decode=True`、`max_completion_tokens=1`、`min_tokens=1`）。
4. P 在算的过程中**逐层 push**；每层算完就发，D 收到第 L 层即可做第 L 层的注意力。
5. 全部层推完，P 释放请求并通知 D，D 解码。

**四件事对比**：**解决什么问题**——拉取把「P 先算完、D 后拉」变成两个阶段，实现简单、便于兼容；逐层推把「传输」与「计算」重叠，理论上能提前开始解码。**怎么实现**——两者都落在 vLLM 的上游连接器接口上（scheduler 侧连接器管「何时释放/何时等」，worker 侧连接器管「怎么搬」），昇腾只是把实现换成自己的。**代价**——拉取要等整段 KV 传完（延迟是串行的）；逐层推需要 P 与 D **同时在位**，并引入 metaserver 这个控制面，失败模式更多。**什么时候不该用**——P/D 同机时对齐开销可能盖过收益；模型小、KV 少（< 100 MB）时两种都看不出差别。

还有两条变体值得记住：**`MooncakeD2RHConnectorV1`** 把 KV 先拉到本地 host 内存再进设备（used when host 侧备份更合适，例如配合内存池）；**`MooncakeConnectorV2` + `SparseKVOffload`** 能把稀疏注意力的 KV 直接落到 Decode 侧已有的 `SparseKVOffloadManager` host 池（限于 A3，950DT/950PR 不支持，需要 ModelRunner V2 与 `use_fused_overlap=false`）。

## 传输要多久：把字节除以带宽

{{fig:ascend-pd-transport|同样的 512 MiB KV：机内 HCCS 是 0.7–1.4 ms 量级，跨机 400GE 是 10.7 ms，200GE 是 21.5 ms——后者已经与几十步解码同量级。}}

```python
tokens = 4096
layers, kv_heads, head_dim, elem = 32, 8, 128, 2
b = tokens * 2 * layers * kv_heads * head_dim * elem
print(f"{tokens} token 的 KV：{b / 1024 ** 2:.0f} MiB（{b / tokens / 1024:.0f} KiB/token）")
links = [("HCCS 392 GB/s（A2 机内）", 392.0), ("HCCS 784 GB/s（A3 机内）", 784.0),
         ("RoCE 400GE（50 GB/s）", 50.0), ("RoCE 200GE（25 GB/s）", 25.0)]
for name, gbs in links:
    print(f"{name:26s} {b / (gbs * 1e9) * 1e3:6.1f} ms")
```

```output
4096 token 的 KV：512 MiB（128 KiB/token）
HCCS 392 GB/s（A2 机内）          1.4 ms
HCCS 784 GB/s（A3 机内）          0.7 ms
RoCE 400GE（50 GB/s）          10.7 ms
RoCE 200GE（25 GB/s）          21.5 ms
```

**怎么读这张表**：**先看口径**——带宽按规格换算（`GB/s = Gb/s ÷ 8`），有效带宽还要扣协议开销、并发传输竞争与拓扑瓶颈；这些数字是**算术下界**，不是实测。**再看结论**——机内搬 512 MiB 是「不到 1.5 ms」的事，跨机 200GE 要 20 ms 以上；如果一步 decode 是 20–40 ms，那跨机 200GE 的一次 KV 传输等于十几到二十步解码的时间。**所以**：小规模先同机放 P 与 D（1P1D 在同一台 8 卡机上用不同卡），要跨机就优先 400GE、或者把 P/D 放进同一个超节点域里走灵衢/HCCS；否则 PD 分离省下来的 TPOT 会被传输吃回去。**什么时候不该用分离**：KV 体量小、要求低延迟单请求、或者网络还没按官方检查清单验证过（`hccn_tool` 查链路、`/etc/hccn.conf`、TLS 设置要跨节点一致）。

## 与 Mooncake 配合：传输引擎落在 ADXL 上

「谁在搬」这一层的分工是：**vLLM 负责 KV 连接器接口，vllm-ascend 负责把接口接到 Mooncake 的 Transfer Engine，Mooncake 的 Ascend Direct Transport 建在 CANN 的 ADXL 能力上**。Mooncake 文档写得很清楚：这个 Transport 是一个传输适配层，支持 **Host-to-Device、Device-to-Host、Device-to-Device**，可用 HCCS、RDMA 等协议；编译时打开 `USE_ASCEND_DIRECT`（旧的 `USE_ASCEND` 现在选同一个）。昇腾侧教程给的编译命令正是 `cmake .. -DUSE_ASCEND_DIRECT=ON`。

几条与昇腾强相关的工程事实：

- **TENT 后端**（`MC_USE_TENT=1`）用 HIXL 的 AutoConnect 会话模式，需要 **CANN/HIXL 9.2.0 或更新**；9.1.x 及更早在会话未关时注销内存区域会失败，那类版本用经典 `ascend` transport。
- **FabricMem**（`MC_ASCEND_ENABLE_USE_FABRIC_MEM`）用于 Mooncake Store 访问远端 Host 内存，要求 **CANN 9.0+ 与 HDK 26.0+**，且只在受支持的 A3 平台上有意义；vllm-ascend 的 EPD 文档也补充了一条：「普通 HCCS 设备传输并不等于 Store 能访问远端 Host 内存」。旧版 `HCCL_INTRA_PCIE_ENABLE` / `HCCL_INTRA_ROCE_ENABLE` / `ASCEND_GLOBAL_RESOURCE_CONFIG` / `ASCEND_ENABLE_USE_FABRIC_MEM` 这几个环境变量由连接器保持原样，**要在启动进程前配好，改传输方式必须重启服务**。
- **默认参数**（Mooncake 文档）：传输超时 `MC_ASCEND_TRANSFER_TIMEOUT` 默认 10000 ms、线程池 `MC_ASCEND_THREAD_POOL_SIZE` 默认 16（1–32）、ADXL/HIXL 引擎基端口 `MC_ASCEND_BASE_PORT` 默认 20000、RDMA TC/SL 未设时回退到 `HCCL_RDMA_TC` / `HCCL_RDMA_SL`。这些都会在并发与长序列下影响表现，调之前先看文档而不是猜。
- **版本与依赖**：`AscendStoreConnector` 的 Mooncake 后端要求 **Mooncake ≥ 0.3.14.post1**，且其 wheel 需要 **glibc ≥ 2.35**（所以 `mooncake-transfer-engine-npu` 不进 `requirements.txt`，只进镜像与 CI）；这正是「容器里 CRC 报 Glibc 版本错」那类 FAQ 的根因。

## 连接器家族：一个注册入口，四类用途

{{fig:ascend-pd-connectors|register_connector() 注册的四类：点对点 KV（拉 / 推 / 先落 host）、池化（跨请求复用）、卸载与稀疏 KV、组合与其它。}}

上一页提到过，`register_connector()` 会同时**覆盖上游同名连接器**与**新增昇腾连接器**。按用途分：

- **点对点**：`MooncakeConnectorV1`（拉）、`MooncakeConnectorV2` / `MooncakePushConnector`（逐层推）、`MooncakeLayerwiseConnector`、`MooncakeD2RHConnectorV1`。
- **池化**：`AscendStoreConnector`（后端可切 Mooncake / Memcache / Yuanrong）、`MooncakeConnectorStoreV1`、`LayerwisePoolConnector`；另外 `LMCacheMPConnector` 是 vLLM 内置的，昇腾只是按文档接上（MP 模式下 `lmcache server` 存 host 内存）。
- **卸载与稀疏**：`OffloadingConnector`（`_register_with_class_name_alias` 以 `override=True` 覆盖上游，注释写明了原因：上游的 worker 侧假设 KV 被 pack 成一个 Tensor，而昇腾把 K/V 分成两个张量，所以只替换 worker 侧的规范化边界，调度器、manager、metrics 与传输生命周期仍用上游）、`PreemptOffloadConnector`、`HiSparseConnector`、`UCMConnector`。
- **组合与其它**：`MultiConnector` → `AscendMultiConnector`、`SfaRemoteD2HConnector`、EC（编码器）连接器与 `weight_transfer`。

**这个注册表就是「共用/替换」的活证据**：接口与生命周期在 vLLM，搬运实现与覆盖注册在 vllm-ascend；被覆盖的每一条都留了注释说明「为什么必须覆盖、将来怎么撤」。

## 拓扑与一份能跑的配置

单机 1P1D 的最小配置（官方 Qwen2.5-VL-7B 教程，1 台 Atlas 800T A2）：

- **P**：`ASCEND_RT_VISIBLE_DEVICES=0`，`vllm serve … --port 13700 --no-enable-prefix-caching --max-model-len 40000 --max-num-batched-tokens 40000 --gpu-memory-utilization 0.9`，`--kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}}'`。
- **D**：同样一套参数，`ASCEND_RT_VISIBLE_DEVICES=1`、`--port 13701`、`kv_role` 改成 `kv_consumer`、`kv_port` 换成 `30100`。
- **Proxy**：`load_balance_proxy_server_example.py --port 8080 --prefiller-ports 13700 --decoder-ports 13701`，负责选 P、拿元数据、选 D（示例只暴露 `/v1/completions` 与 `/v1/chat/completions`，请求 Responses 或 Anthropic Messages API 会 404）。
- **网络前置**：`HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME` 三个变量对齐；`hccn_tool` 逐卡查链路、IP、TLS。要跑多 P（2P1D）就把每个 P 的可见设备与 `kv_port` 错开。

拓扑限制有两条硬约束（官方设计文档）：**不支持异构 P/D**（例如 P 在 A2、D 在 A3）；**不等 TP 只支持 `P_tp > D_tp` 且 `P_tp % D_tp == 0`**，其余组合会在启动期被校验拦下——这也解释了为什么平台配置阶段要顺手做两件事：给 `engine_id` 加随机后缀（避免 P/D 或重启后撞名）、`configure_kv_transfer` 校验端口与配置。超时侧：`MooncakeConnectorV1` 的默认 KV 释放超时是 480 s，长序列或高并发下可用 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 调大；文档明确提醒**调大不会影响正常精度，但 D 挂掉时 P 的显存会被占更久**。

## 池化与 KVPP：把 KV 变成资源

**AscendStoreConnector（KV Cache Pool）** 把 KV 写到外部存储，用于跨请求、跨节点复用。文档给了三个后端的选择口径：**Mooncake** 默认、适合灵活部署与多租户配额；**Memcache**（建在 MemFabric 上，深度适配昇腾，A3 上可用 HCCS 降低传输时延）；**Yuanrong**（基于 openYuanrong Datasystem，适合多节点、Remote H2D 与 openEuler 生态）。约束也写得很具体：硬件 A2/A3/950PR&950DT；Mooncake ≥ 0.3.14.post1；Memcache 需要 `memfabric-hybrid ≥ 1.3.0` 与 `memcache-hybrid ≥ 1.3.0`，且 A3 上必须用独立部署（standalone）模式；混合注意力模型不支持 `kv_load_failure_policy=recompute`；升级池对象时要注意**对象键里含布局指纹与传输模式**，新旧写法不兼容就得换命名空间（文档给了明确的迁移提示）。前缀保留行为由上游参数 `--prefix-cache-retention-interval` 控制（旧的 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 已移除，迁移时要注意默认值从「环境变量」变成「不传即 0」）。

**KVPP（实验特性）** 是另一种思路——不搬，而是**按层切分**：把原本在 TP rank 之间复制的历史 KV（非混合 MLA / SFA 模型）按层分布到不同 rank，同一份 HBM 装更多上下文。文档报告在 950DT 上：GLM-5.2-W4A8C8、单节点 8 卡、TP8+EP 时 KV 容量 **6.25×**；GLM-5.2-W8A8C8-mxfp8、两节点 8 卡、TP8+PP2+EP（38/40 层）时 **5.35×**。**口径必须说清**：这是「同模型、同硬件、同内存预算下开关 KVPP 的 KV 容量比」，**不是吞吐倍数**，也不保证别的模型。它只支持非混合 MLA/SFA，DP 不支持 DCP，图模式只支持 eager / `PIECEWISE`；在 PD 部署里只在 P 侧开启（用 `MooncakeConnectorV2` / `MooncakePushConnector`）。

## 代价、失败模式与不该用的场景

- **显存被挂住**：P 侧为了等 D 来拉，会在超时窗口内一直占着那份 KV；P 节点因此可用显存变少，反过来影响它能接多少预填充请求。超时越长，P 越「贵」。
- **传输引擎初始化失败的放大效应**：FAQ 8 写了一个很具体的坑——Mooncake 报 `TransferEngine initialization previously failed` 时，要先修首个失败原因再重启进程；因为旧版 Mooncake（0.3.11.post1）在初始化失败时会泄漏原生传输资源，vllm-ascend 加了「本进程内不再重试」的保护，但**保护不回收已经泄漏的资源**。升级 Mooncake 包本身不会解除这个保护。
- **控制面单点与不支持的 API**：示例 Proxy 只支持两种生成路由；metaserver（逐层推）与 Proxy 都是要额外照顾的组件。
- **不该用的三种情形**：单卡 / 小模型（KV 小到传输与调度开销占大头）；跨机只有 200GE 且 KV 大（算下来传输时间 ≥ 想要的 TPOT 收益）；团队还没按官方清单把 `hccn_tool`、TLS、容器挂载跑通。

## 迭代改进点

昇腾这条路径的演进顺序很清楚：**先能分离（V1 拉取）→ 让传输与计算重叠（V2 / 逐层推）→ 省掉重复劳动（SFA 直接搬打包好的 C8 主缓存，附件里的写法是「attention 写入量化 NoPE 与 BF16 RoPE 之前先记 cache-write event，连接器等事件后按字节拷贝，不再做一次 INT8 量化」）→ 把 KV 放进外部池（AscendStore + 三种后端）→ 改缓存本身的布局（KVPP 按层分布）→ 配合稀疏注意力把 KV 卸载到 host（SFA KV offload）**。每一步都在回答同一个问题：**KV 到底是「每请求一份、传过去就完」还是「可复用、可分层、可换载体」的资源**。

## 常见误区

1. **「昇腾的 PD 分离是另一套实现」**——接口与生命周期就是 vLLM 的连接器，昇腾换的是搬运实现与默认参数；被覆盖的个别连接器还留了原因注释。
2. **「逐层推肯定比拉取快」**——重叠确实能提前解码，但要多一个 metaserver、要求 P 与 D 同时在线，故障面也更大；KV 小的时候两者没差别。
3. **「有 HCCS 就不用管 RoCE」**——HCCS 只在机内与 HCCS 域内；跨机仍走 RoCE 的 25/50 GB/s 档，必须按上表算账。
4. **「KVPP 的 6.25× 是吞吐提升」**——它是同预算下的 KV 容量比，且只在特定模型与硬件组合上测过。

下一步：把这条链路上最容易翻车的地方收成一份清单——启动报错、精度漂移、性能对比怎么读，都在[踩坑、迁移清单与性能对比]({{base}}/project/llm-inference/ascend-tuning/)。
