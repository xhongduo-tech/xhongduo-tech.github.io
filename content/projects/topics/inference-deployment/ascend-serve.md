---
title: 单机与多机服务部署
summary: 昇腾上的启动命令分成四层：vLLM 通用参数、图模式、--additional-config 字典与进程环境变量；单机先定设备选择，多机在 Ray 与外部 DP 两条路里选一条，启动失败按「设备→环境→版本→资源→捕获→日志」固定顺序查。
points:
  - 启动参数与昇腾特有选项
  - 多机并行配置
  - 常见启动失败与排查
src: "[vLLM-Ascend 快速开始](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) · [附加配置](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html) · [Ray 分布式教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/ray.html) · [vLLM-Ascend FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/ascend-servers, inference-deployment/ascend-setup, inference-deployment/nvidia-multi, llm-inference/ascend-stack, llm-inference/ascend-tuning, llm-inference/vllm-ascend-arch, inference-deployment/ascend-production]
tags: [昇腾, 启动参数, 多机, Ray, DP, 排查]
---

## 场景：同一行命令，三种不同的「不通」

把 GPU 上那份 `vllm serve` 命令搬到达芬奇卡上，会遇到三种完全不同的「起不来」：

- 参数还在，但不生效：旧的 `VLLM_ASCEND_*` 环境变量已经从运行时移除，写了不报错；
- 参数不认识或不兼容：老的 `--attention-backend` 名字、按 GPU 习惯设的块大小 16/64；
- 能启动但在某一层挂掉：资源（207001 / 207008）、模型约束（MLA 头数）、跨机链路。

本页按 vllm-ascend `853b568`（2026-12-23）的 `docs/source/` 与 `examples/` 把启动时需要设的四层参数、设备选择、多机两条路与排查顺序写成可执行步骤。命令与数字以 `v0.35.0rc1` 文档为参照，**先在你的环境里验证**；性能量级一律标注为示例。

## 启动参数分四层

{{fig:ascend-serve-options|四层参数：vLLM 通用参数、图模式、--additional-config 字典、进程环境变量；昇腾特有开关主要在第三层。}}

**第一层：vLLM 通用参数。** `--model`、`--tensor-parallel-size`、`--pipeline-parallel-size`、`--data-parallel-*`、`--max-model-len`、`--max-num-seqs`、`--max-num-batched-tokens`、`--gpu-memory-utilization`、`--quantization`、`--trust-remote-code` 都是上游语义。昇腾只改默认值与约束（例如块大小定成 128），不改这些参数的含义。

**第二层：图模式。** 昇腾默认图路径是 ACLGraph（`torch.npu.NPUGraph` 的捕获/回放），在支持的硬件与编译路径上再叠加 Npugraph_ex 做 FX 图优化（`docs/source/user_guide/feature_guide/graph_mode.md`）。默认 `cudagraph_mode` 是 `FULL_AND_PIECEWISE`，与上游一致：编译期走 PIECEWISE，运行期对均匀 decode 批仍可能走整图。要显式指定：

```bash
vllm serve Qwen/Qwen3-0.6B \
  --compilation-config '{"cudagraph_mode": "PIECEWISE"}'
```

排错时先关图：`--enforce-eager`（或 `cudagraph_mode="NONE"`）能跑、开图就崩，说明问题在图捕获而不是模型本身。另外三个容易忽略的点：`TASK_QUEUE_ENABLE=2` 与图捕获互斥，开图时只接受 1 或 0（`optimization_and_tuning.md:106-110`）；MLA 与图模式同时开时，每个 KV 头对应的 query 数必须是 32 / 64 / 128（FAQ 13）；模型编译路径（`torch.compile` 与编译器融合 pass）已在文档里标记为弃用并计划在下个版本移除，GLM-5.3-Flash、DeepSeek V4、DeepSeek V4.1 Flash 默认走 Breakable ACLGraph，其他模型要试需要设 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（`graph_mode.md`）。

**第三层：`--additional-config`。** 昇腾自己的扩展开关全在这一个 JSON 字典里，在线用 `--additional-config '{"key": value}'`，离线用 `LLM(..., additional_config={...})`。`additional_config.md` 的配置表很长，部署时最常用的是这些：

| 键 | 默认 | 干什么 |
| --- | --- | --- |
| `scheduler_config` | `{}` | 昇腾调度扩展：balance、recompute、DyntraLB、ShortRequestFirst、动态 chunked PP 等 |
| `eplb_config` | `{}` | 上游 EPLB 的昇腾扩展（MoE 专家负载均衡） |
| `pa_shape_list` | `[]` | 批大小命中列表时把注意力从 FIA 切到 PA（FAQ 25，临时旋钮） |
| `enable_cpu_binding` | `True` | ARM 服务器上的昇腾原生 CPU 绑定，可设 `False` 关掉 |
| `weight_nz_mode` | `1` | 权重 NZ 布局：`0` 关，`1` 仅量化权重，`2` 含 BF16/FP16 |
| `fp8_mode` | `"mxfp8"` | 块状 FP8 checkpoint 的执行方式：重量化到 MXFP8 或保留原 float8 权重 |
| `enable_kv_nz` | `False` | KV cache 用 NZ 布局，只对 MLA 模型生效 |
| `enable_fused_mc2` | `0` | 融合 MC2 路径：`0` 关、`1` dispatch-FFN-combine、`2` CANN MegaMoe |
| `runtime_config_hot_reload` | `False` | 打开 `runtime_config.json` 热加载（启动后再改才生效） |
| `xlite_graph_config` | `{}` | Xlite 图模式的配置（openEuler 环境可选路径） |

另外块大小不是参数：昇腾注意力后端声明的内核块大小只有 `[128]`（`vllm_ascend/attention/attention_v1.py:206-207`），平台在 `_setup_worker_and_scheduler` 里调用 `refresh_block_size()`（`vllm_ascend/platform.py:1177`）。别指望改成 16 或 64；不需要手动传 `--block-size`，传了以平台归一化结果为准。

还有一条从 `platform.py:609` 起的 `check_and_update_config` 流程值得知道：启动时会依次做前提补全、量化自动检测、配置归一化、`init_ascend_config`、`validate_features` 与 `validate_model_constraints` 校验，然后才配置调度器、图模式、编译后端与 worker。**很多不支持的组合在启动阶段就被拦下**，所以看到校验类报错时，先去配置面找冲突，而不是怀疑硬件。

**第四层：进程环境变量。** `ASCEND_RT_VISIBLE_DEVICES`（选卡）、`HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME`（通信网卡）、`TASK_QUEUE_ENABLE`、`PYTORCH_NPU_ALLOC_CONF`、`OMP_PROC_BIND` / `OMP_NUM_THREADS`（仓库示例脚本里常见 `false` / `10`）都仍在作用。注意区分：`vllm_ascend/envs.py` 自己只读少量变量（`ASCEND_HOME_PATH`、`HCCL_SO_PATH`、`VLLM_VERSION`、`SOC_VERSION`、`VLLM_ASCEND_ENABLE_BATCH_MEMCPY` 等），其他是 torch_npu / CANN / HCCL 读的。

一个可作起点的单机命令骨架（参数含义见上，数值请按模型与卡重算）：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
vllm serve /path/to/model \
  --host 0.0.0.0 --port 8000 \
  --served-model-name mymodel \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code
```

如果权重是 ModelSlim 量化的，加 `--quantization ascend`；LLM-Compressor 产出的则不用加（`feature_guide/quantization.md:137-190`）。

## 设备选择：可见集合与 --device-ids

{{fig:ascend-serve-devices|五组对照：设了 ASCEND_RT_VISIBLE_DEVICES 之后，--device-ids 填的是列表下标；最后一行最容易被误读。}}

`docs/source/user_guide/configuration/device_selection.md` 把规则写得很清楚，值得整段抄进团队手册：

- `ASCEND_RT_VISIBLE_DEVICES` 在启动 vLLM **之前**设置，它限制进程可见的 NPU；它继续被支持，显式选卡不要求去掉它。
- 没设可见集合时，整数 `--device-ids` 直接按 NPU 编号选；设了可见集合时，`--device-ids` 是**该可见列表的 0 起始下标**，按指定顺序取。
- 省略 `--device-ids` 时，vLLM 按并行配置从可见设备里分配 worker。
- `--tensor-parallel-size` 只决定开几个 worker，不选具体哪几张卡。

两类常见布局：

```bash
# 单机 TP2，选两张不相邻的卡（二选一，别同时用）
unset ASCEND_RT_VISIBLE_DEVICES
vllm serve Qwen/Qwen3-8B --distributed-executor-backend mp \
  --tensor-parallel-size 2 --device-ids 1,3

ASCEND_RT_VISIBLE_DEVICES=1,3 vllm serve Qwen/Qwen3-8B \
  --distributed-executor-backend mp --tensor-parallel-size 2

# 单次启动 2 个 DP 副本，每副本 TP2：一次给全 4 张卡
unset ASCEND_RT_VISIBLE_DEVICES
vllm serve Qwen/Qwen3-8B --distributed-executor-backend mp \
  --data-parallel-size 2 --data-parallel-size-local 2 \
  --tensor-parallel-size 2 --device-ids 1,3,5,7
```

最后一条里 replica 0 用 `1,3`、replica 1 用 `5,7`，本机布局要分配 `DP × TP` 张不同的卡。Python API 没有命令行那种「把可见集合收窄到 device_ids」的归一化钩子，`device_selection.md` 建议直接在 `import vllm` 之前设 `ASCEND_RT_VISIBLE_DEVICES`，`device_ids` 省略或只填连续下标。Ray 后端下 `--device-ids` 无效（只打印警告），设备由 placement group 决定。

把上面的规则写成一小段模拟代码，可以直接拿来做启动脚本的预检：

```python
def resolve(visible, device_ids, tp, total=8):
    """按 device_selection.md 的规则算出选中的 NPU 与进程内设备号。"""
    vis = [int(x) for x in visible.split(",")] if visible else None
    pool = vis if vis is not None else list(range(total))
    if device_ids is None:
        chosen = pool[:tp]
    else:
        ids = [int(x) for x in device_ids.split(",")]
        if vis is not None:
            if any(i >= len(vis) for i in ids):
                return "非法：下标越界"
            chosen = [vis[i] for i in ids]
        else:
            chosen = ids
    if len(chosen) < tp or len(set(chosen)) != len(chosen):
        return "非法：设备数不足或有重复"
    return chosen, [f"npu:{i}" for i in range(len(chosen))]


cases = [("", None), ("", "1,3"), ("4,5,6,7", None), ("4,5,6,7", "1,3"),
         ("4,5,6,7", "3,1"), ("1,3", "1,3")]
for vis, ids in cases:
    print(f"可见={vis or '未设置':7s} ids={ids or '省略':5s} -> {resolve(vis, ids, 2)}")
```

```output
可见=未设置     ids=省略    -> ([0, 1], ['npu:0', 'npu:1'])
可见=未设置     ids=1,3   -> ([1, 3], ['npu:0', 'npu:1'])
可见=4,5,6,7 ids=省略    -> ([4, 5], ['npu:0', 'npu:1'])
可见=4,5,6,7 ids=1,3   -> ([5, 7], ['npu:0', 'npu:1'])
可见=4,5,6,7 ids=3,1   -> ([7, 5], ['npu:0', 'npu:1'])
可见=1,3     ids=1,3   -> 非法：下标越界
```

读最后两行：可见集合是 `1,3` 时再填 `--device-ids 1,3` 会越界，文档明确说这是非法组合；而 `3,1` 的顺序会保留，进程内设备号仍从 `npu:0` 数起。容器挂载还会再限制一层——容器里没给的设备，两种写法都变不出来。

## 单机起服务的最小步骤与检查点

在装好的容器（见[环境搭建]({{base}}/project/inference-deployment/ascend-setup/)）里，快速开始给出的验证链路是：

```bash
vllm serve Qwen/Qwen3-0.6B &
# 等待日志出现 Application startup complete 与 Uvicorn running on http://0.0.0.0:8000
curl --fail http://localhost:8000/v1/models
curl --fail http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "prompt": "Beijing is a", "max_tokens": 5, "temperature": 0}'
VLLM_PID=$(pgrep -f "vllm serve")
kill -2 "$VLLM_PID"
```

检查点按顺序记：

1. **插件被识别**：日志里 `- ascend -> vllm_ascend:register` 与 `Platform plugin ascend is activated`；
2. **HTTP 起来**：`Application startup complete`；
3. **权重接口**：`/v1/models` 返回 200 且包含目标模型；
4. **真正出字**：`/v1/completions` 的 `choices[0].text` 非空——空响应或错误 JSON 都不能算成功（`quick_start/online/qwen3-0.6b.inc.md`）；
5. **优雅退出**：`kill -2` 对应 Ctrl+C，机器上若同时跑了别的 `vllm serve`，先用 `pgrep` 确认 PID。

另外记下启动日志里的两个容量数字：`NPU KV cache size: <N> tokens` 与 `Maximum concurrency for <L> tokens per request: <C>`（FAQ 22 给的例子是 66340 tokens 与 16,384 token/请求时 4.05）。它们是后面判断抢占与调并发的起点，监控页会再用到。

## 多机：先通链路，再选一条并行路线

{{fig:ascend-serve-multinode|多机两条路：Ray 由一个启动命令把 worker 撒到全集群；外部 DP 在每个节点起多个独立引擎，共用一个 DP 地址与 RPC 端口。}}

### 第一步：链路与网络（所有路线共用）

`installation.md` 的 Multi-node deployment 一节要求先把物理链路查明：物理机在同一局域网且互通；RoCE 场景确认每个参与 NPU 端口都连到了预期交换机口。命令按硬件分三套：

```bash
# A2（8 个 NPU 端口）
for i in {0..7}; do hccn_tool -i $i -lldp -g | grep Ifname; done
for i in {0..7}; do hccn_tool -i $i -link -g ; done
for i in {0..7}; do hccn_tool -i $i -net_health -g ; done
for i in {0..7}; do hccn_tool -i $i -netdetect -g ; done
for i in {0..7}; do hccn_tool -i $i -gateway -g ; done
cat /etc/hccn.conf
```

判据：`-link -g` 报 `link status: UP`；`-net_health -g` 在检测 IP 可达时报 `net health status: Success`（`Init` 表示还在初始化，用 `-netdetect -g` 核对检测 IP 后再查）。A3 节点通常有 16 个计算芯片，循环范围改成 `{0..15}`；同一超节点内走 HCCS 时改用 `npu-smi info -m` 与 `npu-smi info -t spod-info -i <卡> -c <芯片>`、`npu-smi info -t hccs -i <卡> -c <芯片>`，看各节点 `Super Pod ID` 是否一致、`hccs health status` 是否 `OK`。950DT 走 UB：`hccn_tool -g -dev_info -i $i`、`hccn_tool -g -link -i $i -u <UDie> -p <port>`、`urma_admin show`。跨节点 ping：A2/A3 RoCE 用 `hccn_tool -i <本地NPU号> -ping -g address <对端 NPU IP>`；A3 HCCS 用 `hccn_tool -i <Phy-ID> -hccs_ping -g sdid <peer-sdid>`；950DT 用 `urma_ping -I <本地 EID> <对端 EID>`。丢包为 0 才算通过，并且**部署用到的每对 NPU 都要双向测**。

### 路线 A：Ray —— 一个 vllm serve 命令拉起全集群

Ray 教程给的步骤是「验证通信环境 → 起 Ray 集群 → 在一个节点上起服务」。关键点是**环境变量必须在 `ray start` 之前设好**，之后再改要重启 Ray 集群；Ray 版本高于 2.1 时还要设 `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1`（`tutorials/features/ray.md`）：

```bash
# head 节点
export HCCL_IF_IP={local_ip}
export GLOO_SOCKET_IFNAME={nic_name}
export TP_SOCKET_IFNAME={nic_name}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
ray start --head

# worker 节点（每个都一样，除了 IP）
ray start --address='{head_node_ip}:6379' --node-ip-address={local_ip}
```

起完用 `ray status` 与 `ray list nodes` 确认节点数与 NPU 数。然后在**任意一个节点**起服务即可，并行策略的常见做法是 `tensor-parallel-size` 取每节点 NPU 数、`pipeline-parallel-size` 取节点数；纯 TP 跨机则把 TP 设成总卡数。教程里的两节点 16 卡例子：

```bash
vllm serve Qwen/Qwen3-235B-A22B \
  --distributed-executor-backend ray \
  --pipeline-parallel-size 2 --tensor-parallel-size 8 \
  --enable-expert-parallel --seed 1024 \
  --max-model-len 8192 --max-num-seqs 25 \
  --served-model-name qwen --trust-remote-code \
  --gpu-memory-utilization 0.9
```

KubeRay 上有两个专属坑（`ray.md`）：worker 一直 pending 时，先在 worker pod 里 `npu-smi info` 看设备插件有没有把 NPU 暴露进去，再在 head 上 `ray status` 看 pending placement group 里请求的资源名——只有 NPU 的集群里，一个要 `GPU` 的 bundle 永远不会被调度。Ray Serve LLM 2.52.1 里 `ray_actor_options.num_gpus: 0` 只对 replica actor 生效，每个 engine worker 默认还要一张 GPU，需要在 `LLMConfig` 里显式写 `placement_group_config.bundles` 的 `GPU` 字段。

### 路线 B：外部 DP launcher —— 每个 DP rank 一个独立引擎

MoE 模型常用 DP × EP：每个 DP rank 是独立进程、独立端口、独立故障域。仓库给了一个 launcher `examples/external_online_dp/launch_online_dp.py`，它按本机 DP rank 数逐份调用 `run_dp_template.sh`，模板收到九个位置参数（可见设备、API 端口、全局 DP、DP rank、DP 地址、DP RPC 端口、TP、PCP、PP）：

```bash
cd examples/external_online_dp
# 节点 0
python launch_online_dp.py --dp-size 4 --tp-size 4 --dp-size-local 2 --dp-rank-start 0 \
  --dp-address <头部节点IP> --dp-rpc-port 12342
# 节点 1
python launch_online_dp.py --dp-size 4 --tp-size 4 --dp-size-local 2 --dp-rank-start 2 \
  --dp-address <头部节点IP> --dp-rpc-port 12342
```

模板里由 launcher 注入的参数是 `--data-parallel-size`、`--data-parallel-rank`、`--data-parallel-address`、`--data-parallel-rpc-port`、`--tensor-parallel-size`、`--prefill-context-parallel-size`、`--pipeline-parallel-size` 与 `--port`；每个本地 rank 用 `TP × PCP × PP` 张连续设备，设备号每节点从 0 数起、与 `--dp-rank-start` 无关。`README.md` 还提醒：模板必须让 vLLM 在前台运行（`tee` 要开 `pipefail`），因为 launcher 每 0.1 秒检查每个本地 rank 的退出码，任何一个非零退出都会清掉所有 rank 的进程组。

模板里的一组环境变量可直接当起点：`HCCL_DETERMINISTIC=True`、`HCCL_BUFFSIZE=1024`、`TASK_QUEUE_ENABLE=1`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=10`、`VLLM_LOGGING_LEVEL="info"`，以及 `ASCEND_RT_VISIBLE_DEVICES=$1`（`examples/external_online_dp/run_dp_template.sh`）。单机上如果只是 DP2 × TP4，还可以参考 `examples/run_dp_server.sh`，它在一条 `vllm serve` 里同时给 `--data-parallel-size 2 --data-parallel-size-local 2 --data-parallel-address 2.0.0.0 --data-parallel-rpc-port 13389 --tensor-parallel-size 4 --enable-expert-parallel`。

怎么选？FAQ 23 的建议很直接：模型能装进单机 NPU 显存就用单机（例：Qwen3-32B BF16 大致需要 4 张 64GB 卡，单机 TP 足够），只有总卡数超过单机容量才上多机。多机内部再按并行形态选：TP/PP 跨机走 Ray；MoE 的 DP × EP 走外部 DP，便于按副本扩缩与隔离故障。

## 启动失败：固定的排查顺序

{{fig:ascend-serve-triage|排查顺序：设备 → 环境 → 版本 → 资源 → 捕获 → 日志时间线；前一行没过不要往后跳。}}

按「先看什么」排成六步，每一步只回答一个问题：

**① 设备在不在。** `npu-smi info` 看不到卡，回到环境层：容器有没有挂载设备、ADR 默认运行时是不是 `ascend`、驱动是否装好（见[环境搭建]({{base}}/project/inference-deployment/ascend-setup/)）。

**② 环境 source 了没有。** 报 `Failed to infer device type` 或 `libatb.so: cannot open shared object file`，FAQ 6 的顺序是：`source /usr/local/Ascend/nnal/atb/set_env.sh`（启用 NNAL）、`source /usr/local/Ascend/ascend-toolkit/set_env.sh`（启用 CANN）、`npu-smi info` 看卡；再不行在 Python 里依次 `import torch; import torch_npu; import vllm` 看在哪一步报错。

**③ 版本判定对不对。** `InvalidVersion` 或 `No module named 'vllm.v1.core.kv_cache_planning'`：dev/editable 构建报告的版本与源码基线不一致，插件挑错了兼容分支；设 `VLLM_VERSION=<源码基线版本>`（例：源码是 0.32.0 就设 `VLLM_VERSION=0.32.0`），它只改判定不改安装版本（FAQ 11）。

**④ 主机资源够不够。** `207001` / `EL0018` / `aclrtMallocHostWithCfg error 207001`：宿主机锁页内存不足（FAQ 26）。根因是驱动用 2 MB 复合页支撑锁页内存，一次 128 MB 请求要 64 个连续 2 MB 块，宿主机被大内存进程占过之后剩下全是 4 KB 碎片，`free -h` 还显示几百 GB 也会失败。查法（FAQ 26 的脚本，统计 Normal zone 空闲 2 MB 块数）：

```bash
ps=$(getconf PAGESIZE 2>/dev/null || echo 4096)
awk -v ps="$ps" 'BEGIN {o = 0; while ((2 ^ o) * ps < 2097152) o++} $4 == "Normal" {s += $(5 + o)} END {print s + 0}' /proc/buddyinfo
```

判读：健康空闲的 2–3 TB 主机通常是几千，接近 0 说明下一次锁页分配很可能失败。缓解分三步：先回收文件缓存（`echo 3 > /proc/sys/vm/drop_caches`，需要 root），再触发合并（`echo 1 > /proc/sys/vm/compact_memory`），回到健康区间后再启动服务；容器侧同时给足 `--shm-size` 与 memlock（大模型配方常用 `--shm-size=64g` 与 `--ulimit memlock=-1`，属常见做法，**在你环境里验证**），但**只加大 `--shm-size` 不会解除 memlock 限制**。设备侧显存不足是另一类，见 FAQ 12：降 `--max-model-len`、调 `--gpu-memory-utilization`、设 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`；多实例共卡时，每个实例的 `--gpu-memory-utilization` 按**总**片上显存的分数设，不是按「第一个实例剩下的」。64 GiB 卡上两个实例各 0.4 即各预算 25.6 GiB，剩下 12.8 GiB 留给开销。

**⑤ 图捕获成不成。** `AclmdlRICaptureBegin ... 207008` 或 `Insufficient_Stream_Resources(EL0009)`：捕获所需流资源不足（FAQ 17）。先 `enforce_eager=True` / `cudagraph_mode="NONE"` 确认确实是捕获问题，然后按顺序试：升级匹配的 HDK/CANN；手动调小 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`；纯 decode 负载试 `FULL` 或 `FULL_DECODE_ONLY`；PIECEWISE 仍失败就按真实负载缩覆盖范围。若报 `EZ9999 ... MLA only support {32, 64, 128}`，那是 MLA 头数约束（FAQ 13），按 TP 让 `num_heads / num_kv_heads` 落进集合。若日志里是 `TASK_QUEUE_ENABLE = 2 during NPU graph capture`，把 `TASK_QUEUE_ENABLE` 改成 1 或 0。注意昇腾的注意力后端对图模式的支持等级不同：`attention_v1` 为 `ALWAYS`，`mla_v1`、`sfa_v1` 及对应的 context parallel 后端为 `UNIFORM_BATCH`——所以你请求的整图模式可能被自动收窄成混合或分段模式，这是设计如此，不是 bug（`graph_mode.md`）。

**⑥ 读最早那条 ERROR。** 不要盯着最后一个 Python traceback（通常是 `EngineCore failed to start`）。`kv_cache_pool_troubleshooting.md:138` 的隔离规则是：把 `vllm serve`、MetaService / `mooncake_master`、传输引擎、CANN `plog` 的日志按时间戳排序，读**最早那条 ERROR**；并把「立即失败」（配置错、挂载缺、端口冲突、连接被拒）与「超时失败」分开，两者指向不同的层。

## 常见误区

1. **把 GPU 上的 `tensor-parallel-size` 直接搬过来当设备选择。** TP 只决定 worker 数量；设备选谁由可见集合与 `--device-ids`（或 Ray placement group）决定。
2. **设了 `--device-ids` 又同时写一个不匹配的可见集合。** 越界会被直接拒；要么只设可见集合，要么在可见集合内填下标。
3. **以为 `VLLM_ASCEND_*` 还在生效。** 迁移已完成，旧变量已移除；昇腾开关只走 `--additional-config`，键名写错有时只打一条 warning 就被丢弃（例如 `eplb_config` 不认识的字段）。
4. **还没确认设备与版本就去调参。** 207001 是宿主机问题，`InvalidVersion` 是版本判定问题，调 `--max-model-len` 救不回来。
5. **把「请求超时」当成「算法慢」。** 跨机/PD 场景先把日志按时间线排一遍，区分是链路层超时还是引擎抢占导致的重算。

启动成功之后，下一步是把指标、健康检查、升级回滚与故障处理补齐：[生产化与运维]({{base}}/project/inference-deployment/ascend-production/)。如果是从 GPU 迁移过来，先看[从 GPU 迁移到昇腾]({{base}}/project/inference-deployment/ascend-migration/)的检查清单。报错签名地图与性能对比口径另见 [踩坑、迁移清单与性能对比]({{base}}/project/llm-inference/ascend-tuning/)。
