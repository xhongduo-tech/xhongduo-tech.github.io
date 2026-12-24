---
title: 踩坑、迁移清单与性能对比
summary: 昇腾上的失败分三类：版本判定与依赖、图捕获与宿主资源、以及性能数字背后的口径。这一页把仓库 FAQ 里被问得最多的条目排成「报错签名 → 根因 → 先做什么」的一张图，再给出一份四层迁移清单（环境 / 模型与精度 / 启动参数 / 验收），最后讲性能对比表的六个同口径条件为什么缺一不可，以及为什么必须看 goodput 而不是只看吞吐。
points:
  - 常见报错与根因
  - 从 GPU 迁移到昇腾的检查清单
  - 性能对比该怎么读
src: "[vllm-ascend FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html) · [Optimization and Tuning](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/optimization_and_tuning.html) · [Additional Configuration](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html) · [Benchmarks README](https://github.com/vllm-project/vllm-ascend/blob/main/benchmarks/README.md) · [vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/ascend-servers, llm-inference/ascend-graph, llm-inference/troubleshooting, llm-inference/vllm-perf, inference-deployment/ascend-serve, inference-deployment/ascend-production, inference-deployment/ascend-migration]
tags: [昇腾, 迁移, 排错, 性能对比, goodput, ACLGraph, 确定性, 锁页内存]
---

## 场景：三条命令，三种失败

把 GPU 上那套 `vllm serve` 搬到昇腾，撞到的其实是三类完全不同的失败：

- **装得上但 import 就挂**：`InvalidVersion`、`No module named 'vllm.v1.core.kv_cache_planning'`——版本判定问题，与硬件无关。
- **跑起来但启动或捕获时炸**：`207008`（流资源）、`207001`（宿主锁页内存）、`EZ9999`（MLA 头数）——资源与算子约束问题。
- **跑得很顺但数字难看**：TPOT 随并发陡增、吞吐只有 GPU 的一半——KV 用满抢占、图没开对、量化没生效，或者对比表本身口径不一致。

这三类的排查路径不重叠，所以第一步不是翻文档，而是先分类：**报错文本属于哪一类，决定了下一步看哪个文件**。

## 报错地图：按签名定位到层

{{fig:ascend-tuning-symptoms|三个最常见的「性能类」症状：TPOT 陡增、捕获失败、前缀命中低；中间是根因，右边是第一个该动的手。}}

把仓库 FAQ 里出现频率最高的签名整理成一张表（每条都能在 `docs/source/faqs.md` 找到出处）：

| 报错签名 | 根因 | 先做什么 |
| --- | --- | --- |
| `InvalidVersion`、`No module named 'vllm.v1.core.kv_cache_planning'` | dev build 报告的 vLLM 版本与源码基线不一致，插件挑错了兼容分支（FAQ 11） | `VLLM_VERSION=<源码基线版本>`；它只改「插件认为的版本」，不改安装版本 |
| `AclmdlRICaptureBegin ... 207008`、`Insufficient_Stream_Resources(EL0009)` | 图捕获所需流资源不足（FAQ 17） | 先 `enforce_eager=True` 确认是捕获问题；再降 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`；纯 decode 负载换 `FULL` / `FULL_DECODE_ONLY`；或升级 HDK/CANN |
| `Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture` | 下发队列优化与 ACLGraph 互斥 | 开图时把 `TASK_QUEUE_ENABLE` 设成 1 或 0 |
| `EZ9999 ... MLA only support {32, 64, 128}` | MLA + 图模式要求每个 KV 头的 query 数为 32 / 64 / 128；DeepSeek-V2-Lite 只有 16 头（FAQ 13） | 调 TP 让 `num_heads / num_kv_heads` 落进集合；或退回 eager / `PIECEWISE` |
| `aclrtMallocHostWithCfg error 207001`、`EL0018 Insufficient_Host_Memory` | 宿主机 2 MB 连续复合页不够（FAQ 26），与卡侧显存无关 | 查 `/proc/buddyinfo`；核对 `--shm-size` 与 memlock（见下一节） |
| `TorchNPU OOM`、日志建议开 `expandable_segments` | 单卡装不下，或动态分配把显存打碎（FAQ 12） | 降 `--max-model-len`；`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 或 `max_split_size_mb:250`；多实例共卡时按**总**片上显存的分数设 `--gpu-memory-utilization` |
| `TransferEngine initialization previously failed` | Mooncake 首次初始化失败后，同进程内后续尝试被主动拒绝（0.3.11.post1 会泄漏原生传输资源，FAQ 8） | 找**最早那条**真实报错并修掉，然后重启进程；单换新包不会解除这道保护 |

还有一条通用排错顺序，来自 `docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md` 的隔离规则：**忽略最后那个 Python traceback（通常是 `EngineCore failed to start`），把 `vllm serve`、MetaService / `mooncake_master`、传输引擎、CANN `plog` 按时间戳排序，读最早那条 ERROR**；同时区分「立即失败」（配置错、挂载缺、端口冲突、连接被拒）与「超时失败」，两者指向的层不同。这套顺序其实就是把上面三类落成动作：**先定位到层，再定位到项，最后才动参数**。

**先盯日志里的三个数**。启动与运行日志里有三行直接决定你怎么读后面的性能：`NPU KV cache size: <N> tokens`（这台卡在这次配置下能装多少 KV token）、`Maximum concurrency for <L> tokens per request: <C>`（按当前最大长度折算的并发上限）、以及运行期的 `NPU KV cache usage: xx%`。前两个数一除就是上面那张 KV 账，第三个接近 100% 时任何延迟抖动都要先怀疑抢占，而不是先怀疑算子。

## 207001：内存还空着，为什么分配失败

这是昇腾上最反直觉的一类报错，值得单独拆开——它完全符合「解决什么问题 / 怎么实现 / 代价」的三段式理解。

**现象**：`free -g` 显示还有几百 GB、`dmesg` 干净、每张卡都健康，但 worker 启动或运行中报 `207001`。

**根因**：昇腾驱动用 **2 MB 复合页**支撑 host 锁页内存，所以一次 128 MB 的请求需要 64 个连续的 2 MB 块。宿主机上同时跑着长期占用大内存的进程时，剩下的空闲内存多半是 4 KB 碎片，内核只能靠 compaction 重建 2 MB 块，而这要消耗 CPU 时间；当 2 MB 块的供给归零，分配就失败——哪怕空闲内存还很多。

**怎么查**：读 `/proc/buddyinfo`，按页大小算 buddy order（4 KB 页是 order 9，ARM64 常见的 64 KB 页是 order 5），统计 Normal zone 里的空闲 2 MB 块；文档给的判定式是 `free_2mb_blocks >= (segment_bytes / 2097152) * local_ranks`。

**怎么缓解**：容器侧给足共享内存与锁页额度（大模型配方建议 `--shm-size=64g`，并配 `--ulimit memlock=-1`），宿主机侧处理长期大内存消费者。仓库文档特别提醒：**只加大 `--shm-size` 不会解除 memlock 限制**。**代价**：这些都是启动前的容器/宿主机动作，容器里改不了，而且必须由平台方配合。**什么时候不该往这上面想**：如果报错是设备侧显存不足，那就属于上一节 OOM 那一行，与锁页内存无关。

## 迁移清单：四层，每层能独立验收

{{fig:ascend-tuning-migrate|从 GPU 迁到昇腾的四层清单：环境、模型与精度、启动参数、验收。层内可独立验证，别四层一起改。}}

**① 环境层**。先对齐版本带（当前是 v0.35.0rc1 配 vLLM v0.35.0、CANN 9.3.0、torch 2.13.0 / torch_npu 2.13.0），dev build 用 `VLLM_VERSION` 校正判定。进程侧两件常被忘的事：`LD_PRELOAD` 挂 TCMalloc 降锁竞争；`CPU_AFFINITY_CONF=1`（对 CPU 瓶颈模型收益最大）。`additional_config.md` 里 `enable_cpu_binding` 默认就是 `True`（ARM 服务器上的昇腾原生 CPU 绑定）。宿主机级调优在 `optimization_and_tuning.md` 里单独成节，并明确写了「必须在宿主机、需要 root、不要在容器里做」：`scaling_governor` 设 `performance`、`vm.swappiness=0`、`kernel.numa_balancing=0`、`kernel.sched_migration_cost_ns=50000`（单位 ns）。

**② 模型与精度层**。量化档位按 FAQ 24 的口径选：BF16 精度最好、显存最大；W8A8 是精度与显存的平衡（32B 级模型在显存吃紧的卡上常用）；W4A8 / W4A4 最省、有精度代价。关键差异在于**量化 checkpoint 得按昇腾的流程重做**（ModelSlim 或 LLM-Compressor），GPU 上产出的格式不保证有对应内核；原生 FP8 checkpoint 只有在支持 FP8 matmul 的卡上才直接服务。

**③ 启动参数层**。块大小由适配层定成 128，别指望 16/64；`--quantization ascend` 对应 ModelSlim 产出。**最容易被静默踩空的一条**：vllm-ascend 自己的环境变量已整体迁到 `--additional-config`，`additional_config.md` 的迁移指南写明迁移已完成、旧环境变量「已从运行时移除、不再生效」——所以从 GPU 抄来的 `VLLM_ASCEND_*` 之类写法不会报错，只是什么都不做（`torch_npu` / HCCL / CANN 的环境变量仍然有效，那是另一层）。另外三个可调旋钮：中等并发下 FIA 可能不是最优，可用 `pa_shape_list` 按 batch size 切到 PA（FAQ 25，官方说明这是临时旋钮）；要可复现结果就 `temperature=0` 加 `LCCL_DETERMINISTIC=1`、`HCCL_DETERMINISTIC=true`、`ATB_MATMUL_SHUFFLE_K_ENABLE=0`、`ATB_LLM_LCOC_ENABLE=0`（FAQ 15）；混合 GDN/KDA 模型共享长前缀命中低时加 `--prefix-cache-retention-interval None`（FAQ 27）。

**④ 验收层**。顺序别反：先用 eager + BF16 与 GPU 贪心输出对齐，再开图、再开量化、最后才开 PD——每加一项都重跑一次对齐，否则分不清偏差来自哪一层。

## 性能对比该怎么读

{{fig:ascend-tuning-compare|性能对比的六个同口径条件，以及读表时先问的三件事。}}

**先看仓库自己的口径**。`benchmarks/README.md` 把三组测试写得很死：latency（输入 32 token、输出 128 token、batch 固定 8，看端到端时延的均值 / 中位 / p99）、throughput（ShareGPT 随机抽 200 条、batch 由 vLLM 自行决定、看吞吐）、serving（同样 200 条，平均 QPS 取 1 / 4 / 16 / inf，`inf` 表示所有请求同时到，其余用固定种子的泊松到达；指标是吞吐加 TTFT 与 ITL 的均值 / 中位 / p99）。硬件是一台 Atlas 800I A2，单模型跑完约 800 秒；做性能测试时建议把 load-format 设成 `dummy`，用随机权重省掉下载时间。这套口径的用途是 PR 门禁——判断某个改动有没有变慢，所以它必然固定，也必然窄。

**再看两个最常被忽略的量**。第一个是 KV 容量，它决定了并发天花板：FAQ 22 给了一条真实日志，`NPU KV cache size: 66340 tokens`，以及「每请求 16,384 token 时最大并发 4.05」。这个 4.05 可以直接算出来，改请求长度也能推：

```python
kv_tokens = 66340  # FAQ 22 里的一条真实日志：NPU KV cache size: 66340 tokens
for req in (2048, 8192, 16384, 32768):
    print(f"每请求 {req:6d} token → 理论并发上限 {kv_tokens / req:5.2f}")
```

```output
每请求   2048 token → 理论并发上限 32.39
每请求   8192 token → 理论并发上限  8.10
每请求  16384 token → 理论并发上限  4.05
每请求  32768 token → 理论并发上限  2.02
```

一旦并发请求把 KV 推到 100%，vLLM 就会抢占请求、之后重算它的 KV，于是出现 FAQ 22 描述的 TPOT 陡增（10–100 ms 量级）——这是容量问题，不是算子问题，调参救不回来。第二个是 goodput：吞吐涨了不等于服务变好，因为 SLO 看的是 ITL 的上尾。下面这段是**固定种子的示意模拟，不是实测数据**，只是为了说明两列数字为什么会打架：

```python
import random

random.seed(7)


def serve(mean_ms, jitter, n=400):
    return [max(1.0, random.gauss(mean_ms, jitter)) for _ in range(n)]


SLO = 50.0
for name, mean_ms, jitter, tps in (("并发 8", 20.0, 4.0, 520.0), ("并发 32", 34.0, 12.0, 780.0)):
    itls = serve(mean_ms, jitter)
    ok = [x for x in itls if x <= SLO]
    p99 = sorted(itls)[int(0.99 * len(itls)) - 1]
    goodput = tps * len(ok) / len(itls)
    print(f"{name}：吞吐 {tps:5.0f} tok/s，达标率 {len(ok) / len(itls):5.1%}，P99 ITL {p99:5.1f} ms → goodput {goodput:5.0f} tok/s")
```

```output
并发 8：吞吐   520 tok/s，达标率 100.0%，P99 ITL  28.5 ms → goodput   520 tok/s
并发 32：吞吐   780 tok/s，达标率 90.2%，P99 ITL  62.7 ms → goodput   704 tok/s
```

读法三条：**其一**，任何加速比先问三件事——哪张卡、什么精度、什么负载，缺一条就不能比；**其二**，别只报吞吐，同时给出 P99 的 TTFT / ITL 与 goodput（满足 SLO 的每秒 token 数）；**其三**，prefill 与 decode 要分开看，块大小 128、量化组合（W8A8 / W4A8 / MXFP4）、图模式开关都会改结果，这类设置必须写进报告。

## 迭代改进点：把踩坑变成护栏

这组 FAQ 的变化方向挺清楚，几乎每条都在做同一件事——把「用户记住一个技巧」换成「系统给出一个信号」：

1. **报错自带建议**：`207008` 这类签名被识别出来后，会把错误连同针对性的调图尺寸建议一起重新抛出，而不是让人去搜论坛。
2. **版本判定可覆盖**：`VLLM_VERSION` 让人显式声明基线版本，而不是被 dev build 的版本号带偏。
3. **配置面收敛**：环境变量整体迁入 `--additional-config` 并在运行时移除旧变量，消掉「设了却没生效」这种最难查的静默错误；`vllm_ascend/AGENTS.md` 同时规定新增配置只能进 `--additional-config`、优先用上游扩展点。
4. **口径写进仓库**：benchmark 的长度、batch、QPS 与到达过程固定在 README 与 JSON 用例里，PR 用同一把尺子判进退。
5. **宿主机项与容器项分开写**：内核参数一栏明确「不要在容器里做」，省掉一轮无效尝试。
6. **部署前离线自检**：`examples/kvpool_envcheck/kvpool_envcheck.py` 用退出码区分「全部通过 / 有告警待人工确认 / 有阻塞项 / 参数写错」（0 / 10 / 20 / 2），把问题挡在 `vllm serve` 之前。

## 常见误区

1. **「同一条命令搬过去就行」**——环境变量已迁走、块大小固定 128、量化 checkpoint 要重做，三处都会安静地改行为。
2. **「加速比可以直接比」**——缺卡型、精度、负载分布任一项，加速比就没有意义。
3. **「`free -g` 还有空闲内存，所以 207001 不是内存问题」**——缺的是 2 MB 连续块，不是总空闲量。
4. **「吞吐涨了 50% 就是更快」**——要看 P99 ITL 与 goodput；TPOT 陡增往往是 KV 用满引发的抢占，属于容量问题而非算子问题。
5. **「碰到 207001 就把 `--shm-size` 调大」**——仓库文档明确写了只加共享内存不会解除 memlock 限制，共享内存与锁页额度要一起配；而且 2 MB 连续块的供给在宿主机侧，容器里调不动。

昇腾这一组到这里收尾。通用侧的调参方法与 benchmark 工具在[性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)，跨硬件的排错套路在[排查手册]({{base}}/project/llm-inference/troubleshooting/)；如果想回到这组的起点，[昇腾软硬件栈]({{base}}/project/llm-inference/ascend-stack/)按层重建了整张地图。
