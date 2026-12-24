---
title: 环境基础：驱动、容器、镜像与版本矩阵
summary: 环境是五层栈，版本自下而上对齐；每层错配都有固定症状，升级时从框架往下重新对一遍。
points:
  - 驱动与运行时的版本对应
  - 容器镜像该装什么
  - 版本矩阵怎么查
src: "[vLLM 源码](https://github.com/vllm-project/vllm) · [vLLM Dockerfile](https://github.com/vllm-project/vllm/blob/main/docker/Dockerfile) · [CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) · [CUDA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/) · [vLLM-Ascend 版本策略](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) · [昇腾兼容性查询](https://info.support.huawei.com/computing/tools/compatibility-query/enterprise/ascend-computing/system-compatibility)"
verified: 2026-12-23
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [ai-servers/server-anatomy, inference-deployment/ascend-setup, inference-deployment/nvidia-single, llm-inference/vllm-perf, inference-deployment/nvidia-multi, inference-deployment/model-prep]
tags: [环境, 驱动, 容器, 镜像, 版本矩阵]
---

## 五层栈：上层要求下层，下层不要求上层

{{fig:env-basics-stack|环境栈的五层：驱动与固件、CUDA 运行时、容器与依赖、推理框架、模型权重；版本自下而上对齐。}}

这五层的关系只有一条：**上层对下层提要求**。驱动太旧会让容器里的 CUDA 运行时起不来；CUDA 运行时与 torch 编译版本不一致会在 `import torch` 就失败；框架与内核依赖不匹配会在跑起来之后才报错——症状出现在哪一层，往往能反推出错配发生在哪一层。

## 版本矩阵怎么查

{{fig:env-basics-matrix|查版本矩阵的顺序：先定框架版本，再看它要求的运行时版本，最后查运行时要求的驱动版本。}}

以 vLLM main（2026-12）为例，仓库里就有两条线索：

- `vllm/envs.py` 里 `VLLM_MAIN_CUDA_VERSION = "13.2"`；
- `docker/Dockerfile` 里 `ARG CUDA_VERSION=13.2.1`，最终基础镜像用 `nvidia/cuda:${CUDA_VERSION}-base-ubuntu…`。

也就是说，这一版 vLLM 的目标运行时是 CUDA 13.2 系列。**驱动版本不要凭记忆**：CUDA 每个小版本都有对应的最低驱动版本，以 NVIDIA 官方兼容表为准。

### 两条线：官方入口各在哪

{{fig:env-basics-query|两条线各自的四个查询入口：左列回答「框架钉住什么、驱动下限是多少」，右列回答「昇腾这一行是哪一整行」。}}

**NVIDIA 线**从上往下查，四步：

1. **框架钉住什么**：`docker/Dockerfile` 的 ARG 与 `vllm/envs.py` 的 `VLLM_MAIN_CUDA_VERSION`（这一版是 CUDA 13.2.1 / 13.2）。
2. **这个运行时要求多新的驱动**：查 [CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) 的 Table 3（CUDA Toolkit and Minimum Required Driver Version for CUDA Minor Version Compatibility）。**已核实**的取值：CUDA 13.x → 驱动 ≥ 580；12.x → ≥ 525（且 < 580）；11.x → ≥ 450（且 < 525）。所以 vLLM main + CUDA 13.2 这一代，宿主机驱动要 ≥ 580。小版本兼容与前向兼容的区别见 [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)。
3. **容器 tag**：`nvidia/cuda:<版本>-base-ubuntu<发行版>`，由 `docker/Dockerfile:103` 的 `FINAL_BASE_IMAGE` 决定；运行时在镜像里，驱动不进镜像。
4. **torch 的轮子**：pip 装到的 torch 自带一份 CUDA 运行时（`torch.version.cuda` 能看到）。按 CUDA 代取 `download.pytorch.org/whl` 上的索引（如 `cu132`），不要与容器里的运行时跨大版本混装。

一条容易看错的：`nvidia-smi` 右上角打印的 `CUDA Version` 是**驱动能支持到的运行时上限**，不是你容器里装的运行时（常见说法，以官方说明为准）。它回答「这个驱动能不能跑 CUDA 13.2」；要看容器里装了什么，得进容器问 torch。

**昇腾线**只有一条硬规则：在 [版本策略与兼容矩阵](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) 里**取一整行**、别跨行拼——官方安装文档写明矩阵里的版本是「作为一个兼容组合验证过」的（`docs/source/getting_started/installation.md:47`）。它另外指向两处：驱动/固件/CANN 对硬件与 Linux 发行版的兼容性查华为的 [Ascend 兼容性查询页](https://info.support.huawei.com/computing/tools/compatibility-query/enterprise/ascend-computing/system-compatibility)，CANN 安装包查 [CANN 下载页](https://www.hiascend.com/cann/download)。vllm-ascend 仓库里不存这张逐条对应表（本页**未核实到一手表格**，以华为页面为准）。逐层安装步骤与五个检查点在 [环境搭建：驱动、CANN 与镜像]({{base}}/project/inference-deployment/ascend-setup/) 按行展开，这里不重复。

### 把版本指纹采集下来，让机器比对

人工对三张表容易错，而且每次排障都要重来一遍。先把「这台机器实际装了什么」收成几行：

```bash
# 宿主机：驱动（昇腾换 npu-smi info 看驱动与固件）
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# 容器里：CUDA 运行时、torch 编的 CUDA 与 NCCL、Python
# CUDA 版 vllm/vllm-openai 的 ENTRYPOINT 是 vllm serve，所以要覆盖成 bash
# 下面的矩阵取自 vllm main @ 2bf3418；换成发布版 tag（如 v0.35.0）时 NCCL 这类行会如实报 ✗
# ——那说明容器不是矩阵描述的那一版，不是脚本坏了
docker run --rm --gpus all --entrypoint bash vllm/vllm-openai:v0.35.0 -lc \
  'python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())"; python --version'
```

`torch.cuda.nccl.version()` 在你那版 torch 上若不存在，NCCL 版本也可以从镜像的 `NCCL_VERSION` ARG 看到（`docker/Dockerfile:81`，这一版是 `2.32.3`）。把采集到的值填进 `seen`，与矩阵行逐项比：

```python
import re

# 矩阵取值来自 vllm main @ 2bf3418（2026-12）：docker/Dockerfile:71-81 与 vllm/envs.py:99
PINNED = {"cuda": "13.2.1", "python": "3.14", "nccl": "2.32.3"}
# 官方表（CUDA Toolkit Release Notes, Table 3）：CUDA 主版本 → [最低驱动, 上限)
DRIVER_BAND = {11: (450, 525), 12: (525, 580), 13: (580, None)}


def vtuple(s):
    return tuple(int(x) for x in re.findall(r"\d+", str(s))[:3])


def mm(s):
    return ".".join(str(x) for x in vtuple(s)[:2])


def check_stack(seen):
    lo, hi = DRIVER_BAND[vtuple(PINNED["cuda"])[0]]
    drv = vtuple(seen["driver"])[0]
    rows = [
        ("驱动", seen["driver"], f">= {lo}", drv >= lo and (hi is None or drv < hi)),
        ("CUDA 运行时", seen["cuda"], mm(PINNED["cuda"]) + ".*", vtuple(seen["cuda"])[:2] == vtuple(PINNED["cuda"])[:2]),
        ("torch 的 CUDA", seen["torch_cuda"], mm(PINNED["cuda"]) + ".*", vtuple(seen["torch_cuda"])[:2] == vtuple(PINNED["cuda"])[:2]),
        ("Python", seen["python"], mm(PINNED["python"]) + ".*", vtuple(seen["python"])[:2] == vtuple(PINNED["python"])[:2]),
        ("NCCL", seen["nccl"], mm(PINNED["nccl"]) + ".*", vtuple(seen["nccl"])[:2] == vtuple(PINNED["nccl"])[:2]),
    ]
    for name, got, want, ok in rows:
        print(f"{'✓' if ok else '✗'} {name:14s} 采到 {got:11s} 期望 {want}")
    return all(ok for *_, ok in rows)


print("A 对齐 →", check_stack({"driver": "580.65.06", "cuda": "13.2.1", "torch_cuda": "13.2",
                              "python": "3.14.6", "nccl": "2.32.3"}))
print("B 错配 →", check_stack({"driver": "575.57.08", "cuda": "13.2.1", "torch_cuda": "13.2",
                              "python": "3.12.8", "nccl": "2.27.3"}))
```

```output
✓ 驱动             采到 580.65.06   期望 >= 580
✓ CUDA 运行时       采到 13.2.1      期望 13.2.*
✓ torch 的 CUDA   采到 13.2        期望 13.2.*
✓ Python         采到 3.14.6      期望 3.14.*
✓ NCCL           采到 2.32.3      期望 2.32.*
A 对齐 → True
✗ 驱动             采到 575.57.08   期望 >= 580
✓ CUDA 运行时       采到 13.2.1      期望 13.2.*
✓ torch 的 CUDA   采到 13.2        期望 13.2.*
✗ Python         采到 3.12.8      期望 3.14.*
✗ NCCL           采到 2.27.3      期望 2.32.*
B 错配 → False
```

`A 对齐 → True` 是「能跑」的最低门槛，`B 错配 → False` 模拟的是「镜像换了、驱动没升、Python 还是旧的」这种常见组合。驱动那行只做下限判断（按上面 Table 3 的规则），具体组合以官方表为准；这份矩阵行也只是 2026-12 的快照。

## 容器镜像该装什么

镜像分三层，原则是**把不变的放进去，把会变的留在外面**：

1. **基础层**：CUDA 运行时镜像（驱动不进镜像，由宿主机提供）。
2. **依赖层**：Python、torch、通信库、推理框架。这一层变化最慢，适合缓存。
3. **权重**：**不要打进镜像**。用挂载或对象存储拉取，否则镜像会随模型更新而反复重建。

冷启动时间主要由权重决定，而不是镜像：

```python
def cold_start(image_gib, weights_gib, net_gbps=10, disk_gbps=2, compile_s=40):
    """冷启动 = 拉镜像 + 读权重 + 编译/图捕获（示例参数）。"""
    pull = image_gib * 8 / net_gbps
    load = weights_gib * 8 / disk_gbps
    return pull, load, compile_s, pull + load + compile_s


for img, w, comp in [(9.8, 15, 40), (9.8, 140, 90)]:
    pull, load, c, total = cold_start(img, w, compile_s=comp)
    print(f"镜像 {img} GiB + 权重 {w:3d} GiB：拉镜像 {pull:4.0f} s，读权重 {load:5.0f} s，"
          f"编译/图捕获 {c} s → 冷启动 {total:5.0f} s")
```

```output
镜像 9.8 GiB + 权重  15 GiB：拉镜像    8 s，读权重    60 s，编译/图捕获 40 s → 冷启动   108 s
镜像 9.8 GiB + 权重 140 GiB：拉镜像    8 s，读权重   560 s，编译/图捕获 90 s → 冷启动   658 s
```

第二行说明两件事：权重越大冷启动越长（弹性伸缩的边界就在这里），以及编译与图捕获时间不能忽略——它和模型结构、内核选择都有关。

## 版本不匹配的典型症状与排查顺序

先把症状和层级对上（症状出现在哪一层，错配往往就在哪一层）：

| 症状 | 最可能的原因 |
| --- | --- |
| 启动即报 CUDA 错误 | 驱动版本低于运行时要求 |
| `import torch` 失败 | torch 编译的 CUDA 版本与运行时不一致 |
| 跑到一半报算子缺失 | 镜像缺依赖，或框架与内核版本不匹配 |
| 同样的镜像在两台机器上表现不同 | 驱动、固件或拓扑不同 |

再补上日志里的报错关键字（文案随手里的版本与平台略有差异，按关键字搜）：

| 报错关键字 | 根因 | 处置 |
| --- | --- | --- |
| `CUDA driver version is insufficient for CUDA runtime version` | 宿主机驱动低于运行时要求（本页：CUDA 13.x 要 ≥ 580） | 升驱动，或换低一代镜像 |
| `ImportError: libcudart.so.13: cannot open shared object file` | 运行时不在 `LD_LIBRARY_PATH`，或 torch 与运行时跨大版本 | 用官方镜像，别把宿主机运行时拼进容器 |
| `no kernel image is available for execution on the device` | 编译目标与卡型对不上（算力架构 / ABI 不匹配） | 对齐整行版本，确认镜像支持该卡型 |
| 昇腾 `libatb.so: cannot open shared object file` | 没 source CANN/NNAL 的环境脚本 | source `ascend-toolkit/set_env.sh` 与 NNAL 的 `set_env.sh` |
| 昇腾 `InvalidVersion` | 装的 vLLM 与 vllm-ascend 判定的基线不一致 | 按兼容矩阵取整行重装 |

{{fig:env-basics-triage|七步自下而上的排查顺序：每一步只有一条判据，失败的那一步就是错配所在的层。}}

1. **宿主机看到卡**：`nvidia-smi` / `npu-smi info`。这一步失败就别往下查，先看设备、驱动、固件。
2. **容器看到卡**：`--entrypoint bash` 绕开镜像的 ENTRYPOINT；昇腾靠 Ascend Docker Runtime 或手工 `--device` 映射。
3. **import torch 成功**：`python -c "import torch; print(torch.version.cuda)"`，与镜像的 CUDA 同代。
4. **设备可用**：`torch.cuda.is_available()`；昇腾是 `torch.npu.is_available()`。
5. **能分配显存**：`torch.zeros(1, device="cuda")`；失败常见于同卡有别的进程或内存碎片（昇腾的 207001 属于宿主机锁页内存问题，见 [环境搭建]({{base}}/project/inference-deployment/ascend-setup/)）。
6. **最小推理跑通**：离线跑一条 prompt、`temperature=0`，这一层才第一次碰内核与图捕获。
7. **服务能应答**：`/v1/models` 与 `/health_generate` 都通过，剩下的才是参数问题。

顺序反过来会把时间花在错的地方：前三步失败是环境错配，与改框架版本无关；到第六步才报错，才可能是框架与内核的组合问题。

<details class="deep" markdown="1">
<summary>升级时按什么顺序动？出问题怎么退回去？</summary>

合理的顺序是「自下而上确认、再切流量」：

1. **先确认宿主机**：新镜像要求哪个运行时 → 查 Table 3 得到最低驱动 → 看宿主机驱动够不够；不够就先升驱动（这影响整台机器上的所有任务，要排窗口）。
2. **再确认镜像**：拉新 tag，只用 `docker run --rm --gpus all --entrypoint bash <镜像> -lc '…'` 做检查，不接流量。
3. **再确认模型与参数**：新镜像配旧参数未必等价，先对齐 `/v1/models`、`/tokenize` 与一条真实 prompt 的输出。
4. **最后切流量**：保留旧镜像的 tag 与启动参数，回滚就是切回旧实例。

三条容易忽略的：驱动是宿主机共享的，升它可能影响仍在跑的旧容器；镜像 tag 写具体版本号而不是 `latest`，否则回滚时说不清「上一次是什么」；昇腾的驱动/固件升级同理，升完要重跑 `npu-smi info` 与容器内最小检查。

</details>

## 常见误区

1. **把驱动打进镜像。** 驱动属于宿主机，容器里只需要运行时。
2. **把权重打进镜像。** 镜像会变得又大又难更新。
3. **升级框架不查矩阵。** 框架升级常常连带要求新的运行时与驱动。
4. **只在一台机器上验证。** 拓扑与固件差异会在扩容时才暴露。
5. **把 `nvidia-smi` 的 CUDA Version 当成容器里的运行时。** 它是驱动支持的上限；容器里装的看 `torch.version.cuda` 与镜像 ARG。
6. **镜像升级、驱动不升。** vLLM main 这一代要 CUDA 13.2（驱动 ≥ 580），升镜像前先看宿主机驱动。
7. **昇腾只升 CANN 不升 torch_npu。** 兼容矩阵里 CANN、torch、torch_npu 是一整行。

下一步：[单机部署]({{base}}/project/inference-deployment/nvidia-single/) 从零跑起一个服务。
