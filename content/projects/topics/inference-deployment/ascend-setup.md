---
title: 环境搭建：驱动、CANN 与镜像
summary: 昇腾环境不是「装驱动 + pip install」，而是六层对齐：宿主机留驱动、固件与容器运行时，镜像里装 CANN、NNAL、torch_npu 与 vllm-ascend；版本按兼容矩阵整行取，装完用五个检查点验收。
points:
  - 驱动与固件
  - CANN 与 torch_npu 版本对应
  - 镜像与依赖
src: "[vLLM-Ascend 安装文档](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html) · [版本策略与兼容矩阵](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) · [vLLM-Ascend 源码](https://github.com/vllm-project/vllm-ascend) · [CANN 下载与文档](https://www.hiascend.com/cann/download)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/ascend-servers, inference-deployment/ascend-serve, inference-deployment/env-basics, llm-inference/ascend-stack, llm-inference/vllm-ascend-arch, inference-deployment/ascend-production, inference-deployment/ascend-migration]
tags: [昇腾, 安装, CANN, torch_npu, 版本矩阵, 镜像]
---

## 三个装坏的环境，三种不同的错

同一批买的昇腾服务器，按同一份「安装说明」装完，往往得到三种完全不同的报错：

- 容器里 `npu-smi info` 看不到卡：问题在宿主机，容器运行时没有把设备绑进来。
- `import vllm` 就失败，报 `Failed to infer device type` 或 `libatb.so: cannot open shared object file`：CANN 或 NNAL 的环境没 source。
- 能 import 但在启动时报 `InvalidVersion`，或者找不到 `vllm.v1.core.kv_cache_planning`：装的 vLLM 版本与 vllm-ascend 判定的基线不一致。

三种错落在三个不同的层上，说明环境搭建的本质不是「装一个东西」，而是**让六层各自就位并且版本互相对得上**。本页按 vllm-ascend main（`853b568`，2026-12-23）的 `docs/source/getting_started/` 与 `Dockerfile` 整理可执行步骤，对应的版本带是 `v0.35.0rc1`；**所有命令在你的环境里先验证再写进脚本**，版本号以你实际要用的那一行为准。

{{fig:ascend-setup-stack|六层分工：驱动与固件在宿主机，CANN、NNAL、torch_npu、vLLM 与 vllm-ascend 在镜像，权重靠挂载；出错层级不同，查法不同。}}

## 一层一层看：每层管什么、怎么验

**宿主机：驱动与固件。** 安装文档的第一步就是 `npu-smi info`（`docs/source/getting_started/installation.md:58`），它要列出预期的 NPU，`Health` 为 `OK`，没有驱动初始化错误。设备名、芯片数和列可能随硬件与驱动版本变化，所以不要死认表格样式，只认「设备都在、健康正常」。验证过的 HDK 版本写在 `mkdocs.yml:185-186`：`26.2.RC1` 对应 A2、A3、Atlas 300I Duo 与 200I Pro；`25.6.RC3.1` 对应 Atlas 850E 与 650E（950DT 产品）。**驱动/固件与 CANN 的逐条对应表不在这个仓库里**，官方安装文档把它指向华为的兼容性查询页与 CANN 下载页；具体某台机器的 Linux 发行版与内核是否被该驱动版本支持，也要查那里——这一条本次**未核实到一手表格**，请以官方查询页为准。

**宿主机：容器运行时。** 容器要看到 NPU，依赖 Ascend Docker Runtime（ADR）。它读的是 `ASCEND_VISIBLE_DEVICES`，在容器启动时把选中的设备和驱动路径绑进去；验证方法只有一条（`installation.md:130`）：`docker info` 的默认运行时必须是 `ascend`，是 `runc` 就说明运行时没生效。安装文档按 ADR 26.3.0 及以上编写，这个版本的默认挂载清单包含 `/usr/local/Ascend/driver/version.info` 与 `/etc/ascend_install.info`；更早的版本要自己 `-v` 挂上去。自定义挂载用 `ASCEND_RUNTIME_MOUNTS` 时注意它**替换**默认清单，务必带上 `base`，否则容器里连 `npu-smi` 都没有。宿主机装不了 ADR 也有退路：手工 `--device` 映射（A2 传 `/dev/davinci0`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 等；A3 每张卡是两个 DIE 设备，要多传 `/dev/davinci1`；950DT 还要 `/dev/ummu` 与 `/dev/uburma`，且没有 `devmm_svm`）。另外 Docker Engine 建议 20.10 及以上：更早的版本不支持 cgroup v2，`--device` 传进去的设备可能不可访问，表现为 NPU 初始化失败（`installation.md`）。

**镜像内：CANN + NNAL。** 预构建镜像里已经有 toolkit、按硬件选的 ops 包，以及提供 `libatb.so` 和 ATB 运行时的 NNAL。若用 CANN 基础镜像，官方推荐的 tag 形状是 `quay.io/ascend/cann:9.3.0_20261203200000-910b-ubuntu22.04-py3.12`（A2），A3 换成 `-a3-`，300I Duo / 200I Pro 用 `-310p-`，950DT 用 `-950-`，openEuler 用 `-openeuler24.03-py3.12`。这些镜像已含 Toolkit、对应硬件的 ops 与 NNAL，不用在容器里重装 CANN（`existing_cann_environment.inc.md`）。如果你是在既有 CANN 环境里装，先确认 `/usr/local/Ascend/nnal/atb/set_env.sh` 与 `libatb.so` 存在，并 source 两个脚本：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`，再 source NNAL 的 `set_env.sh`；CANN 装在其他目录就 source 对应路径。

**镜像内：torch 与 torch_npu。** `v0.35.0rc1` 这一行钉的是 PyTorch `2.13.0` 与 torch_npu `2.13.0.post1+dev20261216`（`mkdocs.yml:189-190`，`versioning_policy.md:26`）。FAQ 18 提醒：安装 vllm-ascend 时 torch_npu 会被覆盖，要自定义 torch_npu 版本，得在装完 vllm-ascend 之后再手动装一遍。

**镜像内：vLLM 与 vllm-ascend。** 仓库 `Dockerfile:49-51` 明确 `ARG VLLM_TAG=v0.35.0`、`ARG VLLM_COMMIT=""`，也就是预构建镜像默认克隆 vLLM 的 `v0.35.0` tag 并以 editable 方式装进去；vllm-ascend 本身作为平台插件被装进同一环境（插件机制见 [vllm-ascend 架构]({{base}}/project/llm-inference/vllm-ascend-arch/)）。

**挂载：权重与缓存。** 权重不进镜像。快速开始给出的默认容器命令把宿主机的 `${HOME}/.cache` 挂到容器内 `/root/.cache`，映射 8000 端口，并用 `-e ASCEND_VISIBLE_DEVICES=0` 选一张卡：

```bash
export IMAGE=quay.io/ascend/vllm-ascend:0.35.0rc1
export MODEL_CACHE="${HOME}/.cache"
mkdir -p "$MODEL_CACHE"
docker run --rm --name vllm-ascend --shm-size=1g \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -v "$MODEL_CACHE:/root/.cache" -p 8000:8000 -it "$IMAGE" bash
```

这条命令假设 ADR 已就位（默认运行时为 `ascend`）；没有 ADR 的主机要改用上一节的手工设备映射。`--shm-size=1g` 只够跑小模型演示，模型一大、并发一高，还要按宿主机内存给足，否则可能撞上 207001（详见[服务部署]({{base}}/project/inference-deployment/ascend-serve/)那一页）。

## 版本对应关系怎么查

{{fig:ascend-setup-matrix|v0.35.0rc1 的一整行：vLLM、CANN、torch/torch_npu、Python、Triton Ascend 与 Mooncake 一起确定。}}

查版本只有一条硬规则：**在 `docs/source/community/versioning_policy.md` 的 Release compatibility matrix（第 24 行表头，第 26 行是 `v0.35.0rc1`）里选一整行**，不要跨行拼。官方安装文档也写明了：这张表里的版本是「作为一个兼容组合验证过」的，不要随意混用不同 release 的组件。

`v0.35.0rc1` 这一行可以逐格读出来：vLLM `v0.35.0`，Python `>= 3.10, < 3.13`，Stable CANN `9.3.0_20261203200000`，PyTorch / TorchNPU `2.13.0 / 2.13.0.post1+dev20261216`，Triton Ascend `3.6.0+dev20261215`，Mooncake `0.3.14.post1`，memfabric-hybrid / memcache-hybrid `1.3.1`，flash-linear-attention-npu `26.11.0.dev20261210`。上一行 `v0.34.0rc1` 则是 CANN `9.3.0_20261128161700`、PyTorch `2.10.0 / 2.10.0.post7`；再往前 `v0.32.0rc1` 配 CANN `9.2.1` 与同样的 `2.10.0` 组合。**要换版本就换整行**，包括 CANN 与 torch_npu。

第二条线索在 `mkdocs.yml:180-196`：`release_*` 变量是文档构建时替换进安装页的值，例如 `release_image_python_version: "3.12"`（镜像内的 Python）与 `release_python_version: ">= 3.10, < 3.13"`（支持的 Python 范围）是两回事，别把范围当成镜像版本。

第三条是命名规则：从 vLLM 0.7.x 起，vLLM Ascend 按 PEP 440 发版且版本号跟 vLLM 对齐；final 版大约每三个月一次，rc 版按需发并配同号的 vLLM 正式版，post 版只做修补（`versioning_policy.md:1-19`）。所以 `v0.35.0rc1` 对应 vLLM `v0.35.0`，`v0.35.0.post1` 也仍然配 `v0.35.0`。

把「这台机器到底是不是这一行」写成可以反复跑的小脚本，比肉眼对表可靠：

```python
# 版本带检查：取值来自 versioning_policy.md 第 26 行（v0.35.0rc1，2026-12-22）
PINNED = {
    "vllm": "0.35.0",
    "vllm_ascend": "0.35.0rc1",
    "cann": "9.3.0_20261203200000",
    "torch": "2.13.0",
    "torch_npu": "2.13.0.post1+dev20261216",
}


def check(installed):
    problems = []
    for key in ("vllm", "vllm_ascend", "cann", "torch", "torch_npu"):
        got = installed.get(key)
        if got is not None and got != PINNED[key]:
            problems.append(f"{key}: {got} != {PINNED[key]}")
    major, minor = installed["python"][:2]
    if not (3, 10) <= (major, minor) < (3, 13):
        problems.append(f"python {installed['python']} 不在 [3.10, 3.13)")
    return problems


ok = {"vllm": "0.35.0", "vllm_ascend": "0.35.0rc1", "cann": "9.3.0_20261203200000",
      "torch": "2.13.0", "torch_npu": "2.13.0.post1+dev20261216", "python": (3, 12)}
print("整行一致" if not check(ok) else check(ok))
mixed = dict(ok, torch_npu="2.10.0.post7", python=(3, 13))
for p in check(mixed):
    print("错配:", p)
```

```output
整行一致
错配: torch_npu: 2.10.0.post7 != 2.13.0.post1+dev20261216
错配: python (3, 13) 不在 [3.10, 3.13)
```

这个脚本故意只做「等值比较 + 解释器范围」，因为版本错的症状往往被当成别的问题；把输出贴进变更记录，比事后猜「当初装的哪版」省事。实机上更省力的方式是跑仓库自带的 `python3 collect_env.py`，它会打印 torch、vLLM、vllm-ascend 与 CANN 等信息（`collect_env.py` 顶部定义的字段含 `vllm_ascend_version`、`npu_info`、`cann_info`）。

## 镜像里到底装了什么

预构建镜像是官方维护的「验证过的整套用户态栈」，快速开始写明其包含 CANN、NNAL、PyTorch、TorchNPU、vLLM 与 vLLM Ascend；A2、A3 与 950DT 的镜像另外带匹配的 Triton Ascend 运行时，Atlas 300I Duo 与 200I Pro 不使用 Triton Ascend。

看 `Dockerfile` 能对上这几件事：

| 层 | 镜像里的做法 | 出处（vllm-ascend @ 853b568） |
| --- | --- | --- |
| 基础镜像 | A2 用 CANN 9.3.0 的 910b Ubuntu 22.04 / Python 3.12 镜像 | `Dockerfile:17` |
| 系统依赖 | git、vim、wget、curl、protobuf、gcc/g++、cmake、numactl、libnuma-dev、libibverbs-dev、libhiredis-dev、clang-15 | `Dockerfile:38` |
| Python 依赖 | modelscope<1.38、ray>=2.47.1,<=2.48.0、protobuf>3.20.0 | `Dockerfile:45` |
| vLLM | 克隆 `VLLM_TAG=v0.35.0` 并 editable 安装，卸掉 triton | `Dockerfile:49-60` |
| 构建期环境变量 | `SOC_VERSION=ascend910b1`、`TASK_QUEUE_ENABLE=1`、`OMP_NUM_THREADS=1`、`COMPILE_CUSTOM_KERNELS=1` | `Dockerfile:73-87` |
| 内核与传输包 | `flash-linear-attention-npu-a2`、`flash_attn_npu`、`flashinfer-ascend-a2`、`mooncake-transfer-engine-npu`，以及 memfabric_hybrid kernel | `Dockerfile:96-112` |

按硬件选 tag 的对应关系如下（`quick_start.md` 与 `without_ascend_docker_runtime.inc.md` 里的写法）：

| 硬件系列 | 镜像 |
| --- | --- |
| Atlas A2（含 300I A2） | `quay.io/ascend/vllm-ascend:<version>`，openEuler 加 `-openeuler` |
| Atlas A3 | `quay.io/ascend/vllm-ascend:<version>-a3` |
| 300I Duo / 200I Pro | `quay.io/ascend/vllm-ascend:<version>-310p` |
| 950DT（850E / 650E 等） | `quay.io/ascend/vllm-ascend:<version>-a5` |

国内拉取慢时，FAQ 2 给了镜像站写法（`m.daocloud.io/quay.io/ascend/vllm-ascend:<tag>`、`quay.nju.edu.cn/ascend/vllm-ascend:<tag>`），离线机房则用 `docker save` / `docker load` 搬运；某些系统上 `docker pull` 报 `invalid tar header` 时，FAQ 19 的做法是先在正常主机上 `--platform linux/arm64` 拉取并打包再离线导入。还有一条容易忽略的构建细节：官方 A2/A3/950 系列镜像在构建期以 `VLLM_BATCH_INVARIANT=1` 编译并安装了 `batch_invariant_ops`，但这个变量**不会**保留为运行时设置，想用批不变性要在启动时自己设（`batch_invariance.md`）。

## 三条安装路径怎么选

{{fig:ascend-setup-paths|三条路：预构建镜像最快；CANN 镜像 + 安装适合进既有环境；裸机手工装最灵活也最容易漏 NNAL。}}

**① 预构建镜像（首选）。** 上面那条 `docker run` 就是全部安装步骤。检查点只有两个：`npu-smi info` 看到设备；容器里 `import torch; assert torch.npu.is_available()` 通过。

**② CANN 基础镜像 + 安装 vllm-ascend。** 适合你已经有 CANN 镜像、或需要自己控制 vLLM 版本的场景。安装文档给了三种方式，差别在于硬件覆盖与可控性：

- **pip**：目前只支持 **A2**，不会自动支持 A3、300I Duo、200I Pro 或 950DT。先装 vLLM 源码再装 vllm-ascend 轮子：

```bash
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.35.0 \
  pip install -v --no-binary vllm "vllm==0.35.0" \
  --extra-index-url https://download.pytorch.org/whl/cpu/
pip install --extra-index-url https://download.pytorch.org/whl/cpu/ \
  --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
  --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
  "vllm-ascend==0.35.0rc1"
```

装完用包里的构建信息确认目标硬件：`python -c "from vllm_ascend._build_info import __device_type__; print(__device_type__)"`，pip 路径应当打印 `A2`（`install_vllm_ascend.inc.md:67`）。

- **uv**：用 WheelNext 的 wheel variant 按检测到的硬件挑兼容轮子，命令见安装文档的 uv tab；适合想要预构建轮子又要覆盖 A3 等硬件的人。
- **源码**：`git clone https://github.com/vllm-project/vllm-ascend.git` 后在仓库根目录 `pip install -e .`；跟随 main 时安装 `.github/vllm-main-verified.commit` 记录的那个 vLLM 提交（`installation.md` 的开发说明）。纯 CPU 机器上做打包检查时，需要显式给 `SOC_VERSION`（例如 A2 用 `ascend910b1`、A3 用 `ascend910_9391`、300I/200I 用 `ascend310p1`、950DT 用 `ascend950dt_9582`），并可用 `COMPILE_CUSTOM_KERNELS=0` 跳过自定义算子编译——这只验证打包，不是可运行的推理环境。

**③ 裸机 / CANN 环境手工装。** 适用于「高级用户自己管用户态栈」。安装文档给了一份 A2 的示例：下载 `Ascend-cann-toolkit` 并 `--full` 安装，再装对应硬件的 ops 包（示例是 `Ascend-cann-910b-ops`）和 NNAL，然后 source `ascend-toolkit/set_env.sh` 与 `nnal/atb/set_env.sh`。**这段命令只对 A2 成立**：其他硬件包括 950DT 要按官方指南换对应的 ops 包（`base_environment.inc.md` 里特意提示这一点）。手工装最大的坑就是漏 NNAL，症状是 `libatb.so` 找不到。

## 环境变量：哪些还生效，哪些已经失效

昇腾相关变量分成两类：**进程/运行时层**（torch_npu、CANN、HCCL 读的）仍然有效；**vllm-ascend 自己的扩展开关**已经整体迁到 `--additional-config`。`additional_config.md` 的迁移指南写得很直白：迁移已完成，旧环境变量已从运行时移除、不再生效，只支持 `--additional-config`。所以从 GPU 或旧文档抄来的 `VLLM_ASCEND_*` 不会报错，只会静默无效。

| 变量 | 管什么 | 典型值 / 默认 | 依据 |
| --- | --- | --- | --- |
| `ASCEND_VISIBLE_DEVICES` | 容器运行时绑定哪些设备 | `0` 或 `0,1,2,3` | `quick_start.md`、ADR 文档 |
| `ASCEND_RT_VISIBLE_DEVICES` | 进程可见的 NPU 列表 | `4,5,6,7` | `vllm_ascend/platform.py:113` |
| `ASCEND_HOME_PATH` | CANN toolkit 路径 | 默认 `/usr/local/Ascend/ascend-toolkit/latest` | `vllm_ascend/envs.py` |
| `HCCL_SO_PATH` | HCCL 库路径 | 默认 `libhccl.so` | `vllm_ascend/envs.py` |
| `TASK_QUEUE_ENABLE` | 算子下发队列 | 镜像里 `1`；开图时只能用 1 或 0 | `Dockerfile:81`、`optimization_and_tuning.md:106-110` |
| `PYTORCH_NPU_ALLOC_CONF` | NPU 内存分配器 | 平台默认补 `expandable_segments:True`（sleep mode 除外） | `vllm_ascend/platform.py:1204-1223` |
| `VLLM_VERSION` | 只覆盖「插件认为的 vLLM 版本」 | 如 `0.32.0` | FAQ 11 |
| `VLLM_USE_MODELSCOPE` | 从 ModelScope 拉权重 | `True` | `quick_start.md` |
| `VLLM_WORKER_MULTIPROC_METHOD` | worker 启动方式 | `spawn`（离线示例） | `quick_start.md` |
| `CPU_AFFINITY_CONF` | CPU 绑核 | `1` | `optimization_and_tuning.md:113` |
| `LD_PRELOAD` | 换 TCMalloc 降锁竞争 | `<path>/libtcmalloc.so` | `optimization_and_tuning.md:76` |
| `LCCL_DETERMINISTIC` 等 | 可复现输出 | 见下 | FAQ 15 |
| `VLLM_USE_MEGA_AOT_ARTIFACT` | 上游的 Mega AOT 缓存 | 在昇腾上被显式禁用，设 `1` 也无效 | `env_vars.md` |

可复现输出需要一起设的四个变量是 `LCCL_DETERMINISTIC=1`、`HCCL_DETERMINISTIC=true`、`ATB_MATMUL_SHUFFLE_K_ENABLE=0`、`ATB_LLM_LCOC_ENABLE=0`（FAQ 15）；`PYTORCH_NPU_ALLOC_CONF` 的默认注入由平台类 `_set_pytorch_npu_alloc_env` 完成，且如果用户已经写了 `max_split_size_mb` 或 `garbage_collection_threshold`，它不会强行加 `expandable_segments`（`platform.py:1204-1223`）。另外 `VLLM_USE_MEGA_AOT_ARTIFACT` 被禁用带来一个升级期副作用：已有的 Mega AOT 缓存条目会被绕过，升级后首次启动可能要重新编译（`env_vars.md`）。

## 装完怎么验证：五个检查点

{{fig:ascend-setup-verify|五个检查点：前四个只证明环境就位，第五个才真正触发算子与图执行。}}

先做容器内的「最小检查」，这段直接来自安装文档的 verify 片段（`quick_start/ascend_image/verify_container.inc.md`）：

```bash
npu-smi info

python3 - <<'PY'
import torch
import vllm
import vllm_ascend

assert torch.npu.is_available(), "No available Ascend NPU detected in the container"
print("vLLM Ascend environment: OK")
PY
```

看到 `vLLM Ascend environment: OK` 只算通过了前四个检查点。第五步是跑一次真正的离线推理（快速开始以 `Qwen/Qwen3-0.6B` 为例）：写一个两 prompt、`temperature=0.0`、`max_tokens=32` 的 `example.py`，然后用 `VLLM_WORKER_MULTIPROC_METHOD=spawn python3 example.py` 运行。启动日志里应当能看到两行插件识别信息——`Available plugins for group vllm.platform_plugins:` 下有 `- ascend -> vllm_ascend:register`，紧接着 `Platform plugin ascend is activated`。这两行就是「平台插件被当成昇腾了」的证据；如果没有，先查 vllm-ascend 包是否装在当前解释器里。

第五步之所以单独算一个检查点，是因为它才第一次触发融合算子、图捕获与 KV 分配；前四步都过了、第五步挂掉的，几乎都在 OOM、图捕获资源或模型约束这一类，排查顺序见[单机与多机服务部署]({{base}}/project/inference-deployment/ascend-serve/)。

在线服务的最小验证同样是三步：`vllm serve Qwen/Qwen3-0.6B &`，等日志出现 `Application startup complete` 与 `Uvicorn running on http://0.0.0.0:8000`；`curl --fail http://localhost:8000/v1/models`；再发一个 `/v1/completions` 请求，确认 `choices[0].text` 非空。停服务用 `kill -2`（对应 Ctrl+C 的优雅退出），执行前用 `pgrep -f "vllm serve"` 确认 PID 是自己那一个。

## 多机之前的宿主机检查

单机装完不代表能多机。安装文档的 Multi-node deployment 一节要求先确认物理链路，再验证每对节点之间的设备链路；这部分命令在 [服务部署]({{base}}/project/inference-deployment/ascend-serve/)的多机一节按步骤展开，这里只列要准备的工具与判据：

- **A2**：`hccn_tool -i $i -link -g` 应为 `link status: UP`；`-net_health -g` 为 `net health status: Success`；用 `-netdetect -g`、`-gateway -g` 与 `/etc/hccn.conf` 核对检测 IP、网关与网络配置（`installation.md`）。
- **A3**：`npu-smi info -m` 查卡与芯片编号；同一超节点内用 HCCS 时，各节点应报同一个 `Super Pod ID`，每个参与芯片 `hccs health status: OK`；走 RoCE 时对 0–15 号端口做 A2 那套检查。
- **950DT**：NPU 之间走 UB 而不是 RoCE，A2/A3 的 `hccn_tool -i <dev> -<cmd> -g` 顺序在这个产品上会被拒绝，改用 `hccn_tool -g -dev_info -i $i`、`urma_admin show` 与 `urma_ping`；950DT 服务器还要先确认 `/lib/route.conf`、`/etc/hccl_rootinfo.json` 与 `/etc/hixlep` 存在且配置正确。
- **跨节点连通**：A2/A3 RoCE 用 `hccn_tool -i 0 -ping -g address <对端 NPU IP>`；A3 HCCS 用 `hccn_tool -i <Phy-ID> -hccs_ping -g sdid <peer-sdid>`；判据是发出与收到包数相等、丢包率为 0。

## 常见误区

1. **把驱动打进镜像。** 驱动与固件属于宿主机，容器里只需要用户态；容器要看卡靠 ADR 或手工设备映射，镜像里装驱动既不稳也不合规。
2. **`free -h` 还有几百 GB，就不信 207001。** 昇腾宿主机锁页内存用 2 MB 复合页，空闲内存被切碎后即使总量足够也会分配失败（FAQ 26），这不是镜像问题，是宿主机内存管理问题。
3. **跨行混版本。** 例如用 `v0.35.0rc1` 配 `torch 2.10.0` 或 CANN `9.2.1`，症状可能是启动即失败，也可能是跑到某个算子才报错；只取兼容矩阵的一整行。
4. **用 `VLLM_ASCEND_*` 环境变量配开关。** 迁移已完成，旧变量已从运行时移除；昇腾扩展开关只认 `--additional-config`。
5. **容器启动就报 Glibc 版本错误。** 原因是宿主机 Glibc 比镜像新，处理方式见 FAQ 28 的两种办法（`quick_start.md` 的提示）。
6. **只在一台节点上验证镜像。** 多节点的失败大半在链路与拓扑，单机装得再顺也要先跑 `hccn_tool` 检查再谈并行。

下一步：[单机与多机服务部署]({{base}}/project/inference-deployment/ascend-serve/)，把参数、设备选择、多机并行与启动失败的排查顺序一次串起来。想先看软硬件栈与适配层的原因，请读 [昇腾软硬件栈]({{base}}/project/llm-inference/ascend-stack/) 与 [vllm-ascend 架构]({{base}}/project/llm-inference/vllm-ascend-arch/)。
