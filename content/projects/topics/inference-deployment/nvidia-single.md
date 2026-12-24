---
title: 单机部署：从零跑起一个服务
summary: 从拉镜像到第一个 200 响应只有四步：对齐镜像与版本、写一条每个参数都有来源的启动命令、按启动流水线看检查点、按关键字处置六类报错。参数默认值以 2026-12 的 vLLM main 源码为准，性能与显存数字均为示例量级。
points:
  - 安装与启动
  - 第一次请求与常见报错
  - 启动参数怎么选
src: "[vLLM 部署文档](https://docs.vllm.ai/) · [vLLM 使用 Docker](https://github.com/vllm-project/vllm/blob/main/docs/deployment/docker.md) · [在线服务接口与健康检查](https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/README.md) · [NVIDIA CUDA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [inference-deployment/env-basics, inference-deployment/model-prep, inference-deployment/nvidia-multi, inference-deployment/nvidia-production, inference-deployment/nvidia-tuning, llm-inference/deploy-checklist, llm-inference/vllm-perf, llm-inference/troubleshooting, ai-servers/nvidia-servers]
tags: [vLLM, 单机部署, 启动参数, 显存, KV cache, 健康检查, 报错]
---

## 先给结论：一条命令、四个检查点

场景很具体：一台 8 卡机器，驱动装好了，`nvidia-smi` 能看到卡，模型已经拷到 `/models/qwen3-8b`。接下来第一条命令该打什么？

```bash
# 镜像的 ENTRYPOINT 就是 "vllm serve"（docker/Dockerfile:1310），所以镜像名后面直接写参数
docker run --rm --gpus all \
  --ipc=host --shm-size=16G \
  -v /models:/models:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /var/lib/vllm-cache:/root/.cache/vllm \
  -p 8000:8000 \
  vllm/vllm-openai:v0.35.0 \
  /models/qwen3-8b \
  --served-model-name chat \
  --max-model-len 16384
```

这条命令里没有 `--tensor-parallel-size`，没有 `--gpu-memory-utilization`，也没有 `--enable-chunked-prefill`。它们都有默认值，而且是源码里按卡型与场景分档算出来的，先别乱改。镜像 tag 以你实际拉到的版本为准：这一页用 `v0.35.0`（2026-12 的发布版，与本专题其他页的版本口径一致）只是举例。

四个检查点，按顺序过：

1. **进程起来**：日志里出现 `Using max model len 16384`（`vllm/config/model.py:2481`）与 `Uvicorn running on http://0.0.0.0:8000`。
2. **后端选对**：日志里有一张 `Backends selected for <模型>` 表，列出 attention、linear、MoE 各自选的什么后端（`docs/usage/troubleshooting.md`）。
3. **KV 有容量**：`GPU KV cache size: ... tokens, Maximum concurrency for ... tokens per request: ...x`——这一行决定了你能接多少并发。
4. **接口可用**：`/health_generate` 返回 200（不是只看 `/health`），`/v1/models` 里能看到 `chat`。

后面所有的调试都围绕这四行日志和这三个接口展开。

## 镜像与环境：先把版本对齐

镜像里钉住的版本，全部写在 `docker/Dockerfile` 的 ARG 默认值里，文件注释说得很直白：“ARG defaults in this Dockerfile are the source of truth for pinned versions”。2026-12 的 main 上（提交 2bf3418）读到的值：

| 项 | 值 | 位置 |
| --- | --- | --- |
| CUDA 运行时 | 13.2.1 | `docker/Dockerfile:71`（`ARG CUDA_VERSION=13.2.1`） |
| Python | 3.14 | `docker/Dockerfile:72` |
| Ubuntu | 24.04 | `docker/Dockerfile:73` |
| NCCL | 2.32.3 | `docker/Dockerfile:81` |
| 最终基础镜像 | `nvidia/cuda:13.2.1-base-ubuntu24.04` | `docker/Dockerfile:103` |

同一版本在代码里还有一个入口：`vllm/envs.py:99` 的 `VLLM_MAIN_CUDA_VERSION = "13.2"`（`:655` 的默认值读取逻辑也是 `"13.2"`）。这两个数字对得上：镜像用 13.2.1，代码把它记成 13.2 这一代运行时。所以排查的第一步永远是确认你拉的镜像和你要的版本是同一代。

镜像里还有一行值得注意：`ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0`（`docker/Dockerfile:863`）。也就是说这个镜像不依赖 CUDA 兼容层兜底，运行时与宿主机驱动要直接对齐。驱动太旧时症状是启动早期就报 CUDA 初始化失败，而不是“能跑但慢”。具体需要哪个最低驱动版本，看 NVIDIA 的 CUDA 兼容表（本页**未核实** CUDA 13.2.1 对应的精确驱动号）。

进容器前先做三项检查（先在你的环境里验证）：

```bash
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
docker run --rm --gpus all vllm/vllm-openai:v0.35.0 nvidia-smi -L
docker images vllm/vllm-openai --format '{{.Repository}}:{{.Tag}}  {{.Size}}'
```

第一条确认卡与驱动可见；第二条确认容器里也能看到卡（不是只在宿主机可见）；第三条看镜像体积，生产化时这一项会变成硬指标（见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)）。

三个挂载点不是随手写的：

- **模型目录只读挂载**：权重不进镜像。镜像被推来推去，权重跟着走是灾难；许可证和版本管理也麻烦。
- **Hugging Face 缓存**：避免每次容器重启都重新下载。
- **`VLLM_CACHE_ROOT`（默认 `~/.cache/vllm`）**：`torch.compile` 的产物落在这里，挂卷后第二个容器不用重新编译（`docs/deployment/docker.md` 的 “Persist the compile cache across containers”）。这个挂载在多次重启的场景里直接决定冷启动时间。

另外，CUDA 版 `vllm/vllm-openai` 默认以 root 运行（`docs/deployment/docker.md`），生产上可以用内置的 `vllm` 用户（UID 2000、GID 0）：`--user 2000:0`，挂载目录改成 `/home/vllm/...`。

## 一条启动命令，每个参数都要有来源

{{fig:nvidia-single-args|五个参数的“源码默认 / 什么时候改它”。先只用默认值跑通，再逐项改；默认值是按卡型与场景分档给的起点。}}

按顺序解释这条命令里的每个参数，默认值都来自 2026-12 的 main：

**模型路径（位置参数）**——`vllm serve` 的说明里写着不写模型时默认用 `Qwen/Qwen3-0.6B`（`vllm/entrypoints/cli/serve.py` 的 `DESCRIPTION`）。所以第一个参数别省，脚本里也显式写出来。

**`--served-model-name chat`**——默认取模型路径或仓库名（`served_model_name` 默认 `None`，`vllm/config/model.py:365`，`get_served_model_name` 在 `:2634` 兜底）。给一个稳定名字，客户端就不用关心你模型放在哪个目录、换了哪个 checkpoint。

**`--max-model-len 16384`**——默认不是常数，而是从模型配置推导（`vllm/config/model.py` 的 `_get_and_verify_max_len`，从 `:2861` 起）：取 `max_position_embeddings` 之类的推导值、与 tokenizer 的 `model_max_length` 取较小值、滑窗模型再压到滑窗长度，最后过一遍平台的 `check_max_model_len`。不写就是用这个推导值（通常是模型宣称的最大上下文）。后面会算：把它从 128K 压到 16K，单卡并发上限能差近一个数量级。

**`--port`（示例里用的默认 8000）与 `--host`**——`FrontendArgs.port: int = 8000`（`vllm/entrypoints/common/cli_args.py:317`），`host` 默认 `None`；绑监听时为空则按 `0.0.0.0` 处理（`vllm/entrypoints/launchers/launcher.py:503`：`host_part = ... or "0.0.0.0"`）。要对外暴露记得配防火墙或放反代后面。

**`--tensor-parallel-size`**——默认 1（`vllm/config/parallel.py:276`）。单卡装得下就别开；装不下、或者要压 TPOT 才考虑（下一页）。

**`--gpu-memory-utilization`**——默认 `None`（`vllm/config/cache.py:238` 的字段，`gt=0, le=1`）。解析规则在 `resolved_gpu_memory_utilization`（`vllm/config/cache.py:555`）：没设时，若开着扩展 KV cache（`enable_extensible_kv_cache`，CUDA/ROCm 默认开）返回 **1.0**，否则返回 `DEFAULT_GPU_MEMORY_UTILIZATION = 0.92`（`cache.py:202`）。字段注释写得很直接：有了扩展 KV，除非有 vLLM 量不到的显存要留给别人，否则**别设**；设低只是把 KV 池变小。

**`--enable-prefix-caching` 与 `--enable-chunked-prefill`**——默认都是 `True`（`cache.py:291`、`scheduler.py:172`），即默认就开，不需要在命令行重复。KV 块粒度 `DEFAULT_BLOCK_SIZE = 64`（`cache.py:201`）。

**`--kv-cache-dtype`**——默认 `auto`，跟随模型 dtype（`cache.py` 的 `cache_dtype`）。长上下文、显存紧时再评估 fp8（见 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)）。

**`--api-key`**——默认不设。设了也只认证 `/v1`、`/v2`、`/inference`、`/cohere` 前缀；`/health`、`/health_generate` 等同机的其它接口不认证（`cli_args.py:365-372` 的字段注释明确写了 “Do not rely on `--api-key` alone to secure vLLM”）。所以它不能当唯一的安全边界，出口还要靠网络隔离与反代。

**`--disable-log-stats`**——默认 `False`（`vllm/engine/arg_utils.py:623`），统计日志默认开，间隔由 `VLLM_LOG_STATS_INTERVAL` 控制、默认 10 秒（`vllm/envs.py:54`）。这条日志里就有 running/waiting 队列与 KV 使用率，调参时把它保留。

**别再用 `python -m vllm.entrypoints.openai.api_server`**：2026-12 的 main 里这个文件已被标为 deprecated，警告文本写着将在 v0.37.0 移除，并指向 `vllm serve`（`vllm/entrypoints/openai/api_server.py:26-29` 与 `:53`）。旧脚本迁移时把入口换成 `vllm serve` 即可。

## 启动的六个阶段，每个阶段看什么

{{fig:nvidia-single-startup|六个阶段与对应日志关键字。卡在某一阶段，就看那一阶段的关键字有没有出现；没有，问题就在它前面。}}

这张图是排查的主干。展开说三个阶段：

**① 参数校验阶段**：除了上面那些默认值，还会有整数性检查。TP 必须整除注意力头数（`model.py:1726`，报错原文是 `Total number of attention heads (32) must be divisible by tensor parallel size (3).`）；`max_num_batched_tokens` 与 `max_model_len` 之间也有一条：**关掉分块预填充时**，`max_num_batched_tokens < max_model_len` 会直接报错，文案大意是“这等于把可接受的最长序列限制在 max_num_batched_tokens，请调大它或调小 max_model_len”（`vllm/config/scheduler.py` 的 `verify_max_model_len`）；另外 `max_num_batched_tokens` 不能小于 `max_num_seqs`。

**② 绑定端口阶段**：`setup_server` 先调 `bind_server_socket` 再创建引擎，源码注释写着 “workaround to make sure that we bind the port before the engine is set up. This avoids race conditions with ray”（`vllm/entrypoints/launchers/launcher.py`，`setup_server`）。这解释了一个常见误判：**端口被占的报错出现在加载权重之前**，日志末尾还没有任何“loading”字样，不要以为是在加载阶段挂的。

**③④⑤ 加载、捕获与定容**：权重加载完会打印内核选择表；随后是 CUDA graph 捕获与预热；最后才是 KV 定容。扩展 KV 的字段注释（`cache.py:420` 起）说明了顺序：先预留地址范围，等 CUDA graph 捕获完再按实测空闲内存提交物理页——所以 KV 大小是“量出来的”，不是启动时估出来的。定容结果就是那行 `GPU KV cache size`，`docs/serving/parallelism_scaling.md` 里的示例长这样：

```text
GPU KV cache size: 643,232 tokens, Maximum concurrency for 40,960 tokens per request: 15.70x
```

**⑥ 就绪**：`Application startup complete.` 之后才能接请求。注意 `/health` 200 只说明“进程与引擎活着”；要确认“现在真能生成”，用 `/health_generate`（`docs/serving/online_serving/README.md`：`/health` 是 liveness，`/health_generate` 是 readiness，还会让空闲 rank 跑一次 dummy forward）。

## 复算：KV 池与并发上限

`--max-model-len` 到底值多少钱？拿一个 8B、GQA 的模型（32 层、8 个 KV 头、头维 128、bf16）算一遍。KV 每 token 字节数 = $2 \times \text{层数} \times \text{KV 头数} \times \text{头维} \times \text{字节数}$：

```python
# 复算：一个 8B GQA 模型的 KV 账本（Llama-3.1-8B 的架构参数）
layers, kv_heads, head_dim, bytes_per = 32, 8, 128, 2      # bf16：2 字节
kv_per_token = 2 * layers * kv_heads * head_dim * bytes_per
print(f"每 token KV = {kv_per_token} 字节 = {kv_per_token / 1024:.0f} KiB")

card_gib, weights_gib, runtime_gib = 80, 15, 6              # 示例量级
kv_gib = card_gib - weights_gib - runtime_gib
kv_tokens = int(kv_gib * 1024**3 / kv_per_token)
print(f"一张 80 GiB 卡，权重 {weights_gib} GiB、运行时 {runtime_gib} GiB → KV 池约 {kv_gib} GiB，即 {kv_tokens:,} tokens")
for mml in (131072, 32768, 16384, 8192):
    print(f"  max_model_len={mml:6d} → 最大并发约 {kv_tokens // mml:4d} 条")
```

```output
每 token KV = 131072 字节 = 128 KiB
一张 80 GiB 卡，权重 15 GiB、运行时 6 GiB → KV 池约 59 GiB，即 483,328 tokens
  max_model_len=131072 → 最大并发约    3 条
  max_model_len= 32768 → 最大并发约   14 条
  max_model_len= 16384 → 最大并发约   29 条
  max_model_len=  8192 → 最大并发约   59 条
```

这四行的意思：

- 每 token 的 KV 是 128 KiB。模型参数是“一次性”的，KV 是“按 token 累计”的。
- 80 GiB 卡扣掉权重（约 15 GiB，8B × 2 字节 ≈ 14.9 GiB）和运行时保留 6 GiB，KV 池大约 59 GiB、约 48 万 token。
- `max_model_len` 设 128K 时只能同时放 3 条请求；设 16K 能放 29 条，设 8K 能放 59 条。**同一个模型、同一张卡，改一个数字，并发上限差近十倍**。

!!! hint "所以 max_model_len 怎么设"
    按业务里请求的最长“提示词 + 输出”设，不要按模型宣称的上下文设。设得比业务需要大，KV 池被单条请求锁死，排队就上来了；设得比业务需要小，超长请求会被直接拒绝。两边的代价都能提前算出来，别靠猜。上一页 [需求与约束]({{base}}/project/inference-deployment/deploy-planning/) 里的长度分布就是这里的输入。

## 第一次请求：按顺序打四个接口

{{fig:nvidia-single-request|第一次请求的四个检查点：先探活、再列模型、再发请求、最后看指标与日志。}}

```bash
# ① 探活：进程与引擎活着
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8000/health
# ② 就绪：每个 rank 真能跑一次前向
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8000/health_generate
# ③ 列模型：拿到的 id 就是请求里的 model
curl -s http://localhost:8000/v1/models
# ④ 发第一个请求
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

三个容易错的点：

- **`model` 字段填的是 `/v1/models` 返回的 id**，也就是 `--served-model-name` 的值，不是模型目录路径。填错是 404。
- **返回 400 多半是消息结构或模板问题**，不是显存问题。看响应体里的 `message`，它通常会说清是哪个字段。
- **模板对不对，用 `/tokenize` 看**（`docs/serving/online_serving/README.md` 列了 `/tokenize`、`/detokenize`、`/tokenizer_info`）：

```bash
curl -s http://localhost:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"你好"}]}'
```

渲染出来的 token 序列里应该能看到模型期望的对话标记（例如某些模型是 `<|im_start|>user` 这样的特殊 token）。如果这里没有特殊标记、只有纯文本，说明 chat template 没生效——模型会“能说话但不像调过的样子”，而且**不会报错**。

顺便开一个终端看统计日志，它就是后面调参的输入：

```bash
# 每 10 秒一行（VLLM_LOG_STATS_INTERVAL 默认 10）：会打印 running / waiting 队列与 KV 使用率
docker logs -f <容器名> | grep -i 'running\|waiting\|kv'
```

## 六类常见报错：关键字、根因、怎么改

{{fig:nvidia-single-errors|六种启动期报错的关键字、根因与改法。第 ⑥ 条最危险：没有报错，只有输出变差。}}

**① `No available memory for the cache blocks`**（`vllm/v1/core/kv_cache_planning.py:111`）。抛出点在同一文件，报错后紧跟一段“怎么腾内存”的提示（`_more_kv_cache_memory_hint`）：如果 `gpu_memory_utilization` 小于 1.0，它让你调高（并提醒扩展 KV 下默认就是 1.0）；如果已经是 1.0，它会明确说 KV 已经把权重与激活之后的所有设备内存吃满了，让你**降 `max_model_len` 或 `max_num_seqs`**，或者换显存更大的卡。所以看到这句，先确认卡上有没有别的进程，再按这个顺序动。

**② `To serve at least one request with the model's max seq len (...)`**（同一文件）。完整文案里会带上三个数：模型 `max_model_len`、一条最长请求需要的 KV、以及当前可用 KV，最后还会给出“按可用内存估算的最大长度”。这个估算值是上界，不是你必须采纳的值；按业务上限填 `--max-model-len` 就行。不想手算也可以填 `--max-model-len auto`（源码里 `-1` 会被转成 `None`，注释写 “the engine will later auto-fit to available memory”，`model.py:2955` 附近）；此时要看启动日志里有没有 `--max-model-len auto reduced max_model_len`——缩了之后，超过新上限的请求会被拒（`docs/usage/troubleshooting.md`）。

**③ `User-specified max_model_len (...) is greater than the derived max_model_len (...)`**（`model.py:2979` 起）。填的值超过了从模型配置推导出来的上限，报错里会写清 `max_len_key=...` 与 `model_max_length=...` 各是多少。源码同时警告：`VLLM_ALLOW_LONG_MAX_MODEL_LEN` 要极其谨慎地用——用相对位置编码（RoPE）的模型，越过推导长度会出现 `nan`；用绝对位置编码的会触发 CUDA 数组越界。**正确做法是换支持更长上下文的模型**，不是开这个开关。

**④ `Total number of attention heads (...) must be divisible by tensor parallel size (...)`**（`model.py:1726`）。TP 值必须整除头数。反例：32 个头的模型上 `--tensor-parallel-size 3` 直接拒绝。选 2/4/8，或者改用流水线并行切层（`docs/serving/parallelism_scaling.md` 的建议：模型支持 PP 时，可以试 `--tensor-parallel-size 1 --pipeline-parallel-size 3`，因为 PP 允许各 stage 层数不同）。

**⑤ 端口被占**：症状通常是 `OSError: [Errno 98] Address already in use` 一类。因为它发生在绑定阶段（前面讲过，绑定在加载之前），所以日志里还没有加载信息。处置三步：`ss -ltnp | grep 8000` 看占用者；换 `--port`；如果是容器，确认是旧容器没退干净还是宿主机别的东西占了端口。另外 vLLM 有 `find_process_using_port` 来定位占用进程（`vllm/utils/network_utils.py:229`，注意它在 macOS 上直接返回 `None`，因为 psutil 那边拿不到）。

**⑥ 分词器与 chat template 不一致**：这一类不报错，只是质量下降。三个相关参数：`--chat-template` 默认 `None`（不覆盖模型自带的模板，`cli_args.py:89`）；`--trust-request-chat-template` 默认 `False`（不信任请求里自带的模板，`cli_args.py:98`）；工具调用要 `--enable-auto-tool-choice` 配 `--tool-call-parser`，只给前者会在启动时报 `Error: --enable-auto-tool-choice requires --tool-call-parser`（`cli_args.py:626`）。排查方法：`/tokenize` 看渲染结果 + `/tokenizer_info` 看 tokenizer 配置与 chat template（注意 `/tokenizer_info` 默认不注册，要加 `--enable-tokenizer-info-endpoint` 启动，`vllm/entrypoints/common/cli_args.py:179-181`）；多个模板时显式 `--chat-template` 指定文件。这一条在 [模型准备]({{base}}/project/inference-deployment/model-prep/) 里还有更细的核对方法。

## 迭代改进点：三个“以前踩过的坑”

这一页里几个看起来奇怪的默认值，都是被具体问题逼出来的。挑三个讲。

**第一，`gpu_memory_utilization` 从“固定 0.9”变成“扩展 KV 下的 1.0”。** 旧做法是启动时估算显存，给一个保守比例（0.9 或 0.92）防止 OOM。问题是估算不准：估高了 OOM，估低了浪费 KV。扩展 KV 的做法是先把地址范围预留出来，等 CUDA graph 捕获完、测出真正空闲的内存，再按实测值提交物理页（`cache.py` 的 `enable_extensible_kv_cache` 字段注释，`:420` 起）。代价是老经验失效了：习惯性写 `--gpu-memory-utilization 0.9` 在新版上不再是“保险”，而是**主动把 10% 的显存从 KV 池里拿走**。源码甚至在提示里写明了：这个值小于 1.0 时，KV 只能拿到 `gpu_memory_utilization` 预算里剩下的部分。

**第二，批参数默认值从两个常数变成按卡型与场景分档。** `vllm/config/scheduler.py:41-43` 里的 `DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`、`DEFAULT_MAX_NUM_SEQS = 128` 只是测试兜底值；真正生效的是 `EngineArgs.get_batch_defaults()`（`vllm/engine/arg_utils.py:3133`），它读当前设备的显存与名字：≥160 GiB（B200/B300 这类）用 16384 tokens / 1024 序列；≥70 GiB 且不是 A100 的（H100/H200）离线 16384、在线 8192，序列 1024；其余卡离线 8192、在线 2048，序列 256。注释里还专门写了反例：给 A100 设很大的 `max_num_batched_tokens` 反而降低吞吐（PR #17885），所以分档里多了一次设备名检查。还有两个额外分支值得知道：`--performance-mode throughput` 时默认预算与序列数各翻倍（`arg_utils.py:3377`）；多模态 prefix-LM 模型会把 `max_num_batched_tokens` 抬到能装下一个多模态输入（`arg_utils.py:3397` 起）——这说明默认值不只管性能，还管“能不能跑对”。

**第三，分块预填充成为默认，配套的约束也变了。** V1 里分块预填充默认开（`scheduler.py:172` 和文档都这么说），于是 `max_num_batched_tokens` 不必再 ≥ `max_model_len`（关掉它时才有这条硬约束）。代价是又多了一个“长预填充会拖慢同批解码”的问题。

## 常见误区

1. **把 `--gpu-memory-utilization 0.9` 当口诀。** 新版的默认是 1.0（扩展 KV），设低只是把 KV 池变小；只有“同卡还有别的进程”或“有 vLLM 量不到的显存”时才需要设。
2. **`--max-model-len` 按模型上限设。** 这是单机部署里最贵的一个决定，128K → 16K 能让并发上限差 8 倍左右（本文算例）。
3. **只看 `/health` 就接流量。** 文档把两者分工写得很清楚：`/health` 是存活，`/health_generate` 是就绪。
4. **以为端口冲突是加载阶段的问题。** 端口是先绑的；这个错误出现得很早。
5. **`--enforce-eager` 当“提速开关”。** 它跳过 CUDA graph 捕获，只适合调试与测启动时间（`docs/configuration/optimization.md`），稳态解码会更慢。
6. **模板不对时怪模型。** 先 `/tokenize` 看渲染结果；模板错了不报错，只掉质量。
7. **以为 `--api-key` 把服务锁住了。** 它只保护几个前缀，`/health` 之类不认证；安全边界要放在网络层。

## 下一步

单卡跑通之后，接下来的问题都是“一个实例装不下”或“一个实例不够快”：先把单机多卡与多机的并行配置、网络条件与检查点走完，见 [单机多卡与多机]({{base}}/project/inference-deployment/nvidia-multi/)；要上生产，看 [生产化]({{base}}/project/inference-deployment/nvidia-production/) 的镜像分层、探针与指标；要把吞吐与延迟调到位，看 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)。参数与指标口径的理论部分在 [部署清单与调参速查]({{base}}/project/llm-inference/deploy-checklist/) 与 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)；失败模式的系统整理在 [常见故障与排查]({{base}}/project/llm-inference/troubleshooting/)。
