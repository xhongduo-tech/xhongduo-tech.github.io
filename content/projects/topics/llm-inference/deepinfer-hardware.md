---
title: 两条硬件路径：SM100 与昇腾 950
summary: DeepInfer 只有两条硬件路径：NVIDIA SM100 与昇腾 950。硬件差异被收进 platform.py 的 PlatformGPU / PlatformNPU 和两个 tilelang_ops 目录，上层代码只问 PLATFORM。算力上限按仓库里的 FlopsEstimator 与 get_bf16_tflops_limit 复算：每 token 至少 21.3 GFLOP，100% MFU 上限 SM100 约 105.6k tok/s、昇腾 950 约 20.3k tok/s。
points:
  - 两条路径各自依赖的硬件特性
  - 同一份代码怎样落到两种设备
  - 性能与精度的对齐方式
src: "[platform.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/platform.py) · [build.sh](https://github.com/deepseek-ai/DeepInfer/blob/main/build.sh) · [requirements-nvidia.txt](https://github.com/deepseek-ai/DeepInfer/blob/main/requirements-nvidia.txt) · [requirements-ascend.txt](https://github.com/deepseek-ai/DeepInfer/blob/main/requirements-ascend.txt) · [device.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deep_cluster/hardware/device.py) · [examples/README.md](https://github.com/deepseek-ai/DeepInfer/blob/main/examples/README.md) · [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)"
verified: 2026-12-23
updated: 2026-12-24
ran: Python 3.14
see_also: [llm-inference/ascend-stack, llm-inference/deepinfer-overview, llm-inference/deepinfer-runtime, llm-inference/roofline]
tags: [DeepInfer, SM100, 昇腾, NPU, TileLang, 精度对齐]
---

## 只有两条路，没有第三条

DeepInfer 的构建脚本第一行就堵死了「通用」的可能。`build.sh` 的第 5 行是 `case "${DEEPINFER_ACCELERATOR:-}" in`，不设就打印用法并退出；`setup.py:21` 也读同一个变量，值不是 `nvidia` 或 `ascend` 就直接 `RuntimeError`。也就是说：**安装哪套依赖、编译哪些子模块，是构建期的显式决定，没有自动探测**。

反过来，运行期并不读这个变量。`deepinfer/platform.py:283-285` 选平台靠设备发现：

选平台的那一行是 `platform_class = PlatformNPU if accelerator_kind() == "ascend" else PlatformGPU`（`platform.py:283-285`），没有分支判断、没有环境变量开关。

`accelerator_kind()`（`deep_cluster/hardware/device.py:18-23`）先看 `ascend.is_available()`（昇腾驱动与设备节点），再看 `nvidia.is_available()`（`/dev/nvidia*`），都不是就当 CPU。所以「构建期变量」和「运行期探测」是两套机制，别指望只留一个。

另外 `get_bf16_tflops_limit()`（`device.py:161-166`）对这两种之外的卡直接抛 `RuntimeError("unknown GPU type")`。**这不是一个能跑在任意 GPU 上的框架**——这也是为什么它的性能数字只在官方给的两种卡上可比。

## 两条路径的硬件前提

| 项 | NVIDIA SM100 | 昇腾 950 |
| --- | --- | --- |
| 主机与工具链 | CUDA ≥ 13.2，GCC ≥ 13.0，x86_64 或 aarch64 | CANN 9.3，aarch64 |
| Python | 3.12 | 3.12 |
| torch 栈 | `torch==2.13.0+cu132`、`flash-attn-4[cu13]==4.0.0b39` | `torch==2.13.0+cpu`、`torch-npu==2.13.0`、`triton==3.7.1` |
| 集合通信 | NCCL，另强制重装 `nvidia-nccl-cu13==2.32.3` | HCCL（随 CANN，环境变量见下节） |
| vendor 子模块 | FlashMLA、DeepGEMM、DeepEP、DeepSelect | 再加 DeepEP-Ascend、DeepGEMM-Ascend |

注意两个平台的 Python 版本都写死在 3.12，NVIDIA 侧要求 GCC 13 以上。加上「必须有那一种加速卡」，这一组前提决定了它更接近「集群里专机专用的一套镜像」，而不是 `pip install` 就能试的库。

## 分叉点：所有硬件差异都落在这些地方

{{fig:deepinfer-hardware-paths|同一份 Python 分叉到两套后端的八处具体位置：平台对象、tilelang 目录、集合通信、scale 打包 dtype、设备发现、scale-up 域判断、构建依赖、算子库。}}

图里逐项对照了八处。挑几个真正会咬人的说：

**scale 打包 dtype 不同，内核签名就不同。** `PlatformGPU.fp8_sf_type = torch.int32`，`PlatformNPU.fp8_sf_type = torch.int16`。FP8 计算的 block scale 要打进一个整型寄存器里下发，CUDA 侧一个 int32 装 4 个 scale，昇腾侧一个 int16 装 2 个。这属于内存布局和算子签名的差异，不是「换个编译器」能糊过去的。

**NCCL 被限制在 32 个 SM。** `platform.py:83-84` 把 `options.config.max_ctas` 与 `min_ctas` 都设成 `envs.DEEPINFER_NCCL_NUM_SMS`（默认 32）。集合通信的 kernel 只许占 32 个 SM，剩下的一百多个 SM 留给计算，这样通信和计算才能真重叠。昇腾侧用 `HCCL_BUFFSIZE=16` 与 240 / 200 秒的 HCCL 超时（`platform.py:121` 起）控制同类问题。

**scale-up 域在昇腾上恒成立。** `parallel_state.py` 的 `is_within_nvl_domain` 在 NPU 上直接返回 True，CUDA 侧则要问 `deep_ep.get_physical_domain_size` 算实际拓扑。含义是：昇腾路径把「所有可见卡都在一个高速互联域内」当成前提，跨节点的域划分判断在这条路上是关掉的。

**tilelang 算子按目录分家。** `tilelang_ops` 下公共实现 42 个文件，`cuda` 子目录 35 个，`asc` 子目录 34 个，同名同签名，由 `PLATFORM.tilelang_ops_backend`（`"cuda"` 或 `"asc"`）选目录加载。这是「70 多个内核 × 两个后端」的实际形态：公共的部分共用，落地的部分各写一遍。

## 昇腾路径上那串必须对齐的环境变量

昇腾路径的坑几乎都在环境里，`platform.py` 用断言和强制写入来解决。下表按代码顺序整理：

| 环境变量 | 代码里的处理 | 为什么 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` / `ASCEND_RT_VISIBLE_DEVICES` | 必须相等；未设前者则自动抄后者并警告（:94-104） | torch_npu 生态里大量代码仍按 CUDA 的变量看卡号，不一致会错位 |
| `TASK_QUEUE_ENABLE` | 强制 `"0"`（:107） | 关掉昇腾异步任务队列，换取时序与结果可复现 |
| `PYTORCH_NPU_ALLOC_CONF` | 强制含 `pinned_mem_register:True`；与 `pin_memory_expandable_segments:True` 冲突则报错（:113-118） | DeepInfer 的 pinned 主机内存走 `ACL_HOST_REG_PINNED` 注册，没有这个开关就拿不到可注册的锁页内存 |
| `HCCL_BUFFSIZE` | 强制 `"16"`（:121） | 固定集合通信缓冲，避免不同机器默认值导致行为漂移 |
| `TORCH_NPU_DEVICE_CAPABILITY` | 默认 `"9.0"`（:128） | 未设置时按 9.0 走，对应 950 的代际 |
| `TILELANG_DEFAULT_TARGET` | 默认 `"ascend"`（:153） | TileLang 的默认编译目标 |

还有两处机制性的：

`transfer_to_npu`（`platform.py:144-148`）会把 `torch.cuda.*` 整体映射到 `torch.npu.*`，所以昇腾上 `torch.cuda.is_available()` 也是真——读代码时不要被 `torch.cuda` 这个词骗到。另一处是显存探测：`PlatformNPU._ACL_HBM_MEM_HUGE1G = 10` 配合 `aclrtGetMemInfo` 查空闲的 1GB 大页来估算可用显存，而不是只看显存总量。大页能否凑够直接决定 `gpu_memory_utilization` 的账算得准不准。

{{fig:deepinfer-hardware-stack|层次图：模型、调度、采样不写 if is_npu，硬件差异收敛在 PLATFORM 对象、tilelang_ops 的 cuda/asc 目录、vendor 子模块与 torch 后端四层。}}

## 构建：一条命令、两个分支

{{fig:deepinfer-hardware-build|build.sh 的两条分支：export DEEPINFER_ACCELERATOR 决定装哪套依赖与 vendor 子模块，最后都落到同一个 csrc 扩展；它只管构建期。}}

`export DEEPINFER_ACCELERATOR=nvidia|ascend` 之后执行 `./build.sh`，脚本只做四件事：`pip install -r requirements-<平台>.txt`；NVIDIA 分支再 `pip install --no-deps --force-reinstall nvidia-nccl-cu13==2.32.3`；`scripts/build_vendor.sh` 编 6 个 vendor 子模块（产物按 `PLATFORM_TAG="${DEEPINFER_ACCELERATOR}-$(uname -m)"` 分目录）；`scripts/build.sh build` 编 in-tree 扩展。

in-tree 扩展就是 `csrc/`：C++ 调度器、块管理、ZOS 减开销调度、EPLB 专家洗牌全在里面，两种平台共用同一份源码、编成各自的产物。`DEEPINFER_SO_BUILDER_CPUS` 默认 4，嫌慢可以调大。

最后一个容易漏的点：`examples/sweep/run_sweep.sh:28` 也读 `DEEPINFER_ACCELERATOR` 并按 `-nvidia` 之外的默认分支选平台。所以做实验时这个变量最好在 shell 里一直 export 着；但跑 Python 引擎本身不需要它。

## 算力天花板：按仓库自己的口径复算

{{fig:deepinfer-hardware-ceiling|按 FlopsEstimator 的三项公式（MoE + router + logits）算出的每 token 21.30 GFLOP 与两张卡的 100% MFU 上限：SM100 约 105.6k、昇腾 950 约 20.3k tok/s。}}

`llm_engine.py:305` 把 `get_bf16_tflops_limit()` 的返回值当 `tflops_limit` 传给引擎，用途只有一个：把 `FlopsEstimator` 数出来的 FLOPs 换算成 MFU。所以这个函数的三个数字（432 / 2250 / 2500）就是官方口径下「这张卡有多快」的唯一标准。

`FlopsEstimator`（`csrc/engine/flops_estimator.hpp` 顶部注释）的计数规则值得逐条记住：每次乘加计 2 FLOPs；**各计算精度权重均为 1**（FP4 权重不算 4 倍，因为乘加还是在 BF16 里做）；只算主模型，DFlash 草稿模型的 FLOPs 不计入（它被算作加速手段而非模型工作量）；只计主要收缩运算，不计 norm、激活这类小算子；vision 部分注释里明确写了尚未实现，本页也没算；被拒绝的验证行照样计入。

按这三项（40 层 MoE MLP、router、logits）算出每 token 的 FLOPs，再除以峰值算力：

```python
# 复算 FlopsEstimator 里「每 token」的 40 层 MoE 三项，并换算成单卡算力上限
hidden, width, layers = 5120, 2304, 40   # config.json
routed, topk, shared, vocab = 384, 6, 1, 129280

moe = 2 * 3 * hidden * width * (topk + shared) * layers   # 2 * 3 * hidden * width * (topk + shared) * n_layer
router = 2 * hidden * routed * layers                      # 2 * hidden * n_routed_experts * n_layer
logits = 2 * hidden * vocab                                # 2 * hidden * vocab_size
total = moe + router + logits
print(f'MoE    {moe / 1e9:7.2f} GFLOP  {moe / total:6.1%}')
print(f'router {router / 1e9:7.2f} GFLOP  {router / total:6.1%}')
print(f'logits {logits / 1e9:7.2f} GFLOP  {logits / total:6.1%}')
print(f'合计   {total / 1e9:7.2f} GFLOP/token（不含注意力投影、mHC、Engram）')
print()
for name, tf in [('SM100 x86_64', 2250), ('SM100 aarch64', 2500), ('Ascend 950', 432)]:
    cap = tf * 1e12 / total
    print(f'{name:14s} {tf:4d} TFLOPS -> 100% {cap / 1000:6.1f}k tok/s | 30% {cap * .3 / 1000:5.1f}k | 10% {cap * .1 / 1000:5.1f}k')
```

```output
MoE      19.82 GFLOP   93.0%
router    0.16 GFLOP    0.7%
logits    1.32 GFLOP    6.2%
合计     21.30 GFLOP/token（不含注意力投影、mHC、Engram）

SM100 x86_64   2250 TFLOPS -> 100%  105.6k tok/s | 30%  31.7k | 10%  10.6k
SM100 aarch64  2500 TFLOPS -> 100%  117.4k tok/s | 30%  35.2k | 10%  11.7k
Ascend 950      432 TFLOPS -> 100%   20.3k tok/s | 30%   6.1k | 10%   2.0k
```

读法很重要。**105.6k tok/s 是「MFU = 100%、且只算三项」的上限**，不是预测。真实解码还要加注意力投影、稀疏注意力的 QK/AV、mHC、Engram，还要被权重读取带宽、EP 通信和批大小拖住。把 30% MFU 当成现实参照更靠谱：SM100 上约 31.7k tok/s，昇腾 950 上约 6.1k tok/s，比值正好是 2250 : 432 的 5.2 倍。

这里有一个读数字时的陷阱：**benchmark 的 MFU 与吞吐都是相对 `tflops_limit` 算的**。同一个绝对吞吐在两张卡上算出的 MFU 能差 5.2 倍。看到官方 benchmark 给了 MFU，先确认它写的是哪种卡。

## 怎么证明两种卡算出来是同一串 token

这才是「对齐」的真正含义。`examples/README.md` 有一张精度对齐表：

| 项 | NVIDIA | 昇腾 950 |
| --- | --- | --- |
| 并行度 | EP4 / CP2 / DP2 | EP16 / CP8 / DP2 |
| nextn（MTP 深度） | 5 | 5 |
| 开关 | 批不变开、MTP varlen 关、ZOS 开 | 同左 |
| 短测 | 5 个样本，输出 ≤ 128 token | 同左 |
| 长测 | PPL 输入 16389、输出 4096 | 同左 |

判据在 `tests/models/offline_decode_ppl.json`：按 `platform → workload（short / long）→ DP rank` 分键存 golden 值，逐值比较，不是「误差小于 1e-3」。为什么敢用精确比较？因为确定性与固定点采样把两件事都钉死了——归约顺序由确定性开关固定，采样由 `(seq_seed, position)` 的序列号决定（见 {{base}}/project/llm-inference/deepinfer-runtime/）。所以「换个平台」在设计上是**不该换答案**的。一旦某条 rank 的值变了，修掉的是 bug，不是调阈值。

跑这张表要有耐心：短测 NVIDIA 超时 10 分钟、昇腾 60 分钟；长测 30 分钟；而昇腾首次运行要现场编译内核，**超过 20 分钟**。第一次跑就挂在超时上的，多半不是逻辑错。

性能基准的卡数也记在 `examples/README.md`：SM100 用 4 卡 prefill + 64 卡 decode，昇腾 950 用 8 NPU prefill + 64 NPU decode，**都要求在一个 scale-up 域内**。这也是上一节那句「昇腾上 `is_within_nvl_domain` 恒为 True」的前提：它只在单域部署下才是对的。

## 两条路径怎么选

| 你的情况 | 该走哪条 |
| --- | --- |
| 已有 H100/H200 或其它非 SM100 卡 | 都不行：`get_bf16_tflops_limit` 直接报错，需要改代码 |
| 有 SM100，追求单卡吞吐 | NVIDIA 路径：2250 / 2500 TFLOPS 口径 |
| 只有昇腾 950 集群 | 昇腾路径：注意 8 NPU 起步的基准、环境变量与首次编译 |
| 只是想知道数字对不对 | 拿 `examples/README.md` 的表在两种卡上各跑一次，比 `offline_decode_ppl.json` |

## 本页未核实的部分

- **SM100 对应的具体产品型号**：源码只写 `is_sm_major_10()` 与整数 2250 / 2500，没有注明卡名；2250 是 dense BF16 还是别的口径，仓库同样没写。
- **昇腾 950 的硬件规格**：HBM 容量与带宽、432 TFLOPS 是哪种精度口径、8 NPU 是一颗封装还是多颗，仓库里都没有说明。
- **CANN 9.3 / torch 2.13 的公开状态**：只在 `requirements-*.txt` 里出现，未在公开渠道核实。
- **vendor 子模块的具体版本**：`.gitmodules` 只给了仓库地址，编译哪一支由 `scripts/build_vendor.sh` 决定，本页未逐行核对。
