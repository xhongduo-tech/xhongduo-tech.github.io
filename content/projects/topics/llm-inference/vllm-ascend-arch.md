---
title: vllm-ascend 架构：插件注册与适配层
summary: vllm-ascend 不是 fork，而是一个硬件插件：通过 vllm.platform_plugins 入口点把 NPUPlatform 交给上游，再用覆写 hook 的方式换掉执行面（注意力后端、算子、量化、图执行、通信、连接器），调度与 KV 账本留在上游；越不过去的地方才进 patch/，且每条补丁都写明删除条件。
points:
  - 平台插件机制：昇腾怎样被识别为一种平台
  - 适配层替换了哪些组件
  - 哪些代码与上游 vLLM 共用，哪些是昇腾独有
  - 版本跟随策略与兼容矩阵
src: "[vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend) · [vLLM 平台插件机制](https://github.com/vllm-project/vllm/blob/main/vllm/plugins/__init__.py) · [硬件可插拔 RFC #11162](https://github.com/vllm-project/vllm/issues/11162) · [vllm-ascend 版本策略](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-servers, llm-inference/ascend-stack, llm-inference/vllm-arch, llm-inference/vllm-v1, inference-deployment/ascend-setup, inference-deployment/ascend-serve, llm-inference/ascend-pd, inference-deployment/ascend-migration]
tags: [vLLM-Ascend, 插件, NPUPlatform, patch, 适配层]
---

## 场景：同一份命令，凭什么认出这是昇腾

GPU 上那条 `vllm serve` 命令拿到昇腾机器上，第一件事既不是加载模型，也不是建 KV 池，而是让 vLLM 回答一个问题：**当前平台是谁**。它要选注意力后端、选集合通信实现、决定图执行怎么包装、决定量化方法清单——这些在 GPU 上都是「CUDA 那一套」，在昇腾上必须换成 NPU 的。

vllm-ascend 的答案不是「改上游代码」，而是**插件**。这个选择决定了后面所有结构：能通过扩展点做到的就注册进去，做不到的才打补丁，补丁还要写清楚将来怎么删。

## 平台插件：一个入口点，一个类名

vLLM 侧只认四个插件组（`vllm/plugins/__init__.py`）：`vllm.general_plugins`（所有进程加载）、`vllm.platform_plugins`（首次取 `current_platform` 时加载）、`vllm.stat_logger_plugins`、`vllm.endpoint_plugins`。平台插件组的机制是标准的 Python entry point 查找：`load_plugins_by_group()` 用 `importlib.metadata.entry_points(group=...)` 列出候选再逐个 `plugin.load()`；`vllm/platforms/__init__.py` 的 `resolve_current_platform_cls_qualname()` 把结果拼成类路径，`_current_platform` 在第一次访问时**惰性实例化**（源码注释给了原因：不能在 import 期解析，否则 plugins 还没加载）。

vllm-ascend 这一侧只需要几个函数（`vllm_ascend/__init__.py`）：`register()` 返回字符串 `"vllm_ascend.platform.NPUPlatform"`；`register_connector()` 注册 KV 与 EC 连接器；`register_model()` 注册模型；`register_model_loader()` 注册权重加载器（bigtensor / netloader / rfork）；`register_service_profiling()` 生成服务化 profiling 配置。每个「非 register」的入口都会先调 `_ensure_global_patch()`，注释把原因说得很清楚：**vLLM 会在 engine-core 子进程里加载 general plugins，而测试的 conftest 钩子不会跑在那些子进程里，所以影响调度器与引擎代码的全局补丁必须从这些入口点装**。

{{fig:vllm-ascend-plugin-load|加载路径：entry point → register() → NPUPlatform；三个进程各自加载插件，两批 patch 的落点不同——平台 patch 在 worker 启动前装好，worker patch 在 NPUWorker 初始化时装。}}

`NPUPlatform` 的几个类属性就把身份说完了：`_enum = PlatformEnum.OOT`（out-of-tree，不污染上游枚举）、`device_type = "npu"`、`dispatch_key = "PrivateUse1"`、`device_control_env_var = "ASCEND_RT_VISIBLE_DEVICES"`、`ray_device_key = "NPU"`、`simple_compile_backend = "eager"`（默认关掉 torch.compile 的默认后端，换成自己的编译后端）。**为什么用 OOT**：上游不必维护「if 是 NPU」的分支，硬件差异被收进一个类；**代价**是这个类要覆写的 hook 很多，上游每加一个 hook 都要跟着补。

## 平台类覆写了什么：hook 到实现的对照

`vllm_ascend/platform.py` 有 1800 多行，但真正决定架构的是一组 `@classmethod` 覆写：

| hook | 返回 / 动作 | 换掉了什么 |
| --- | --- | --- |
| `get_attn_backend_cls` | 交给 `attention/backend_selector.py` 的查表 | 注意力后端（FIA / MLA / FA3 / Sparse） |
| `get_static_graph_wrapper_cls` | `compilation.acl_graph.ACLGraphWrapper` | 静态图捕获与回放 |
| `get_compile_backend` / `get_pass_manager_cls` | `AscendCompiler` / `GraphFusionPassManager` | torch.compile 后端与 FX 融合 pass；同时 `use_inductor=False` |
| `get_device_communicator_cls` | `NPUCommunicator` | 集合通信（底层 HCCL） |
| `get_punica_wrapper` | `PunicaWrapperNPU` | LoRA 的 BGMV/SGMV 打包 |
| `get_kv_cache_config_builder_cls` | `AscendKVCacheConfigBuilder` | KV 配置构建（多组 cache、布局） |
| `supported_quantization` | `ascend`、`compressed-tensors`、`fp8`、`mxfp8` 等 | 量化方法清单 |
| `check_and_update_config` | 一串配置归一化 | 启动期配置的最终形态 |

`check_and_update_config()` 值得单独看，因为**昇腾真正「改行为」的地方几乎都在这一个函数里**（源码顺序）：配日志 → `prepare_model_prerequisites` → `maybe_auto_detect_quantization` → `_fix_incompatible_config` → `init_ascend_config` → 校验特性与模型约束 → `_configure_scheduler` → `_update_compilation_modes` → `_setup_compile_backend` → `_setup_worker_and_scheduler` → 若启用 KV 传输则**给 engine_id 加随机后缀**（注释写明：让 P/D 节点或重启后不撞车，且幂等）→ `configure_kv_transfer` → 再做一轮校验 → `_set_pytorch_npu_alloc_env`。

这里能读出两条设计取向：第一，**配置归一化放在平台类里而不是散落在算子代码里**，所以「块大小默认 128」「图模式被收窄成 PIECEWISE」这些事实都集中可查；第二，**校验前移**，`validate_features`、`validate_model_constraints` 在启动阶段就把不支持的组合拦下来，而不是等第一个请求才挂。**代价**是这个函数长、分支多；**好处**是启动失败的原因明确，而不是「跑到一半报错」。

## 配置面：所有差异最终落到一个字典里

看完 hook 还剩一个问题：这些昇腾专属开关从哪来？答案是上游给插件留的 `--additional-config`（离线模式是 `additional_config={...}`），再加上平台类里 `check_and_update_config()` 中的 `init_ascend_config()` 一步——它把这个字典变成有类型的 `AscendConfig`（`vllm_ascend/ascend_config.py`）。

`docs/source/user_guide/configuration/additional_config.md` 里有两件事值得记住。**其一**，原先一长串环境变量已整体迁到这里，迁移指南明确写着「迁移已完成，旧环境变量已从运行时移除、不再生效，只支持 `--additional-config`」。**其二**，字段已经铺得很开：图模式的 `xlite_graph_config`、细粒度 TP 的 `finegrained_tp_config`、调度器扩展的 `scheduler_config`（balance / recompute / DyntraLB / ShortRequestFirst / 动态 chunked PP）、EPLB 的 `eplb_config`、性能旋钮 `pa_shape_list` / `enable_shared_expert_dp` / `multistream_overlap_shared_expert`、量化相关的 `weight_nz_mode` 与 `enable_batch_invariant`，还有调试设施 `dump_config` / `runtime_config_path`。

**为什么这么做**：环境变量是进程级的、不可校验、也没法随配置对象传进每个 worker；字典可以序列化进 vLLMConfig、跨进程下发、在启动期一次性校验。**代价**：键名写错不会都有优雅的报错——以 `eplb_config` 为例，不认识的字段只打一条 `warning_once` 就被丢掉（`EplbConfig.from_additional_config`），校验法则写在 `_validate()` 里（例如 `load_window_bins` 必须落在 2–256）。**什么时候要去读它**：从 GPU 抄命令过来、发现某个开关「设了没反应」时，第一件事就是核对它有没有被搬进 `--additional-config`；这一条也写进了第 7 页的迁移清单。

## 两批 patch：为什么分 platform 与 worker

`vllm_ascend/patch/__init__.py` 开头把机制写得很清楚：这个包有两个子目录——`platform/` 放 **worker 启动之前**应用的补丁，由 `pre_register_and_update()` 里的 `adapt_patch(is_global_patch=True)` 调用；`worker/` 放 **worker 启动时**应用的补丁，由每个 worker 的 `__init__` 里的 `adapt_patch(is_global_patch=False)` 调用。分开的理由有两层：进程边界（平台配置时 worker 还没起来）与作用域（有些补丁只应影响本进程的模型执行，不该改 engine core）。

补丁的注释格式本身是个迭代成果：每条都写 Target（改哪个上游符号）、Why（为什么必须改）、How（开关是什么）、Related PR（上游 PR 编号，或说明没有）、Future Plan（**什么时候删**）。举三个能看出「改法与删除条件」的例子：

- `patch_fused_moe`：上游模型直接 `from vllm.model_executor.layers.fused_moe import FusedMoEFactory`，昇腾必须在模型 import 之前把它指到 `AscendMoERunner`，所以要改包 `__init__` 与 layer 模块两处绑定。Future Plan 写着：等上游提供 MoE runner 的后端分发/插件钩子后删除。
- `patch_engine_core`：以前 `patch_balance_schedule` 和 `patch_dyntra_lb_core` 各自包装 `EngineCoreProc.run_engine_core`，形成一条**依赖 import 顺序**的隐式包装链；现在合成一个包装函数，用显式 `if/elif` 在运行时选 `DyntraLBDPEngineCoreProc` 还是 `BalanceDPEngineCoreProc`，原上游入口在 import 时存起来。这是典型的迭代改进点：功能没变，但把隐式顺序依赖改成了显式选择。
- `patch_eplb`：上游 EPLB 的平台能力检查把 NPU 排除在外，且异步 workspace 迁移没有逐层提交后的回调；补丁只暴露能力位并刷新 Ascend 的查找，router 行为与负载范围仍由下游实例拥有。删除条件是「上游 `EplbPlatformBackend` 接口可用」。

**代价**：补丁与上游符号强耦合，上游一改签名就要跟；所以仓库把 main 与 vLLM main 的对齐做成每日定时任务，并维护两个 pin 文件（见下一节）。**什么时候不该写补丁**：`vllm_ascend/AGENTS.md` 给了优先级——优先现有的上游扩展点（注册连接器、注册算子、覆写平台 hook），补丁次之，向 upstream 提交 PR 最好。

## 共用与替换：边界画在哪

{{fig:vllm-ascend-reuse|左列是上游原样复用的部件，右列是昇腾替换或扩展的部件。边界不是一刀切：调度器的部分行为、KV 布局与块大小、前缀缓存边界也会被 patch 改写。}}

**判据可以写成一句话：换「执行面」，留「决策面」**。调度器怎么做迭代级组批、块表怎么分配、块哈希怎么链、请求状态机怎么走——这些与硬件无关，留在上游；算子吃什么布局、注意力用哪个融合核、图怎么捕获、all-reduce 走谁、KV 怎么传——这些由硬件决定，换成昇腾实现。

但边界会被越过，越过的原因都很具体：

- **KV 布局与块大小**：`AscendAttentionBackend.get_supported_kernel_block_sizes()` 返回 `[128]`，`refresh_block_size()` 把默认块大小也设成 128；`vllm_ascend/core/` 里还有 `AscendMLAAttentionSpec` 之类的布局描述（component_major / token_interleaved）与非连续 KV 视图。块池与块表仍在上游，**块的语义与形状是昇腾的**。
- **调度器行为**：`patch_balance_schedule`（把 prefill 与 decode 分开调度）、`patch_dyntra_lb_core`（PD 解码侧的跨 rank 动态负载均衡）、`vllm_ascend/core/` 下的几个 scheduler 变体（`short_request_first_scheduler`、`decoder_append_prefill_scheduler`、`dyntra_lb_scheduler`）。这些默认关闭，开启后才接管。
- **连接器**：`register_connector()` 把上游的 `MultiConnector`、`OffloadingConnector`、`CPUOffloadingSpec` 等**按名字覆盖**成昇腾实现（`kv_transfer/__init__.py` 里能看到 `_registry.pop(name)` 后再注册），还新增 `MooncakeConnectorV1/V2`、`AscendStoreConnector` 等一批。这是共用部件里被「改名替换」最多的一类。

## 版本跟随：v0.35.0rc1 ↔ v0.35.0

昇腾插件的版本号与 vLLM 一一对齐（PEP 440）：`v0.35.0rc1` 配 vLLM `v0.35.0`，同一行还钉了 CANN 9.3.0、torch 2.13.0 / torch_npu 2.13.0、Triton-Ascend 3.6.0、Mooncake 0.3.14.post1、Python 3.10–3.12。**为什么这么紧**：插件要覆写上游内部接口（`EngineCoreProc.run_engine_core`、注意力后端基类、KV 规范类），接口一变就必须同步。

{{fig:vllm-ascend-version|版本带的对应关系（取自仓库 community/versioning_policy.md，2026-12-23）：每个 rc 配同名 vLLM 正式版，同时钉 CANN 与 torch_npu。}}

main 分支的对齐是「逐提交」的：`.github/vllm-main-verified.commit` 记录验证过的 vLLM main 提交，`.github/vllm-release-tag.commit` 记录对应的发布 tag；PR 流程、main2main 定时任务、每日测试与覆盖率任务都读这两个文件，Dockerfile 里的 `VLLM_TAG` / `VLLM_COMMIT` 与之一致。代码里则用 `vllm_version_is("0.35.0")` 之类的分支吃掉小版本差异（`vllm_ascend/worker/worker.py`、`platform.py` 里都能看到）。

**踩坑点**（FAQ 11）：从源码装出的 dev 版本报告的版本号与源码不一致（例如报告 `0.32.1` 但源码基于 `0.32.0`），插件会挑错兼容分支，表现为 `InvalidVersion` 或 `No module named 'vllm.v1.core.kv_cache_planning'`；这时用环境变量 `VLLM_VERSION=0.32.0` 覆盖「插件认为的 vLLM 版本」即可——它不改安装版本，只改判定。

## 算一笔：适配层有多大

仓库里的 `vllm_ascend/` 包（不含 tests，main @ 853b568）共 1120 个 `.py`、约 35.6 万行。按顶层目录拆开看，规模分布本身就说明了适配层的重心：

```python
# vllm_ascend/ 包内 .py 文件与行数（main @ 853b568，2026-12-23）
rows = [("ops", 282, 75340), ("distributed", 178, 71332), ("models", 191, 65176),
        ("attention", 43, 35729), ("worker", 83, 19607), ("quantization", 42, 10844),
        ("patch", 54, 10252), ("core", 13, 6317)]
total_lines, total_files = 355886, 1120
for name, files, lines in rows:
    print(f"{name:12s} {files:4d} 文件 {lines:7d} 行  占 {lines / total_lines:5.1%}")
hw = sum(lines for name, _, lines in rows if name not in ("patch", "core"))
print(f"去掉 patch 与 core：{hw:,} 行，占 {hw / total_lines:.1%}")
print(f"合计 {total_files} 个 .py，{total_lines:,} 行")
```

```output
ops           282 文件   75340 行  占 21.2%
distributed   178 文件   71332 行  占 20.0%
models        191 文件   65176 行  占 18.3%
attention      43 文件   35729 行  占 10.0%
worker         83 文件   19607 行  占  5.5%
quantization   42 文件   10844 行  占  3.0%
patch          54 文件   10252 行  占  2.9%
core           13 文件    6317 行  占  1.8%
去掉 patch 与 core：278,028 行，占 78.1%
合计 1120 个 .py，355,886 行
```

三条读法：**其一**，最大头是 `ops`（7.5 万行）与 `distributed`（7.1 万行），说明真正的工作量在算子与通信，不在「胶水」；**其二**，`patch` 只有 1 万行、约占 3%，绝大部分差异是做成了正规扩展（注册的连接器、算子、后端），补丁确实是例外；**其三**，`core` 只有 6 千行，正好对应「上游的调度与 KV 账本基本没动」——被改写的是布局描述与几个可选的调度器变体。

## 常见误区

1. **「vllm-ascend 是 vLLM 的 fork」**——不是。它不改上游代码，靠 entry point 注入平台类、覆写 hook、注册连接器与算子；补丁是有限例外且带删除计划。
2. **「插件只是加了几个算子」**——它还改了启动期配置（块大小、图模式、量化方法列表）、KV 布局、图执行包装与连接器选择。
3. **「升级 vLLM 只是换个包」**——rc 版与 vLLM 正式版绑定，升级要同时换 CANN / torch_npu 镜像，还要看那两条 pin。
4. **「patch 越少越好，所以能改上游就改上游」**——优先级反了：先用扩展点，其次补丁，最后才是上游 PR；但补丁必须有删除条件。

下一步：这张图里最重要的一块「执行面」是注意力与融合算子——它决定了分页 KV、MLA 与 MoE 在昇腾上怎么跑。[昇腾上的注意力与融合算子]({{base}}/project/llm-inference/ascend-attention/)接着拆这一块。
