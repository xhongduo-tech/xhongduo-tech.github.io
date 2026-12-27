---
title: 单机部署：从零跑起一个服务
summary: 在八卡宿主机只启用一张卡，从核对镜像入口到验收首条回答。用 Qwen3-8B 的真实层数复算 KV，再做一次只改长度上限的反例。
points:
  - 安装与启动
  - 第一次请求与常见报错
  - 启动参数怎么选
src: "[vLLM v0.35.0 镜像](https://github.com/vllm-project/vllm/blob/v0.35.0/docker/Dockerfile) · [容器用法](https://docs.vllm.ai/en/v0.35.0/deployment/docker/) · [探针与在线接口](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/) · [服务参数](https://docs.vllm.ai/en/v0.35.0/cli/serve/) · [Docker 参数](https://docs.docker.com/reference/cli/docker/container/run/) · [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [inference-deployment/env-basics, inference-deployment/model-prep, inference-deployment/nvidia-multi, inference-deployment/nvidia-production, inference-deployment/nvidia-tuning, llm-inference/deploy-checklist, llm-inference/vllm-perf, llm-inference/troubleshooting, ai-servers/nvidia-servers]
tags: [vLLM, 单机部署, 启动参数, 显存, KV cache, 健康检查, 报错]
---

## 八张卡里只启动一张

一台主机有八张卡，驱动已经装好，经过核对的模型快照在 `/models/qwen3-8b`。先回答一个最小问题，能否只把第 0 张卡交给一个容器，用本机客户端拿到一条未被截断的回复？通过以后，才有单卡基准去判断增加卡数的收益。

本文将 Dockerfile、参数与接口锁在 vLLM v0.35.0。命令面向已配置 NVIDIA 容器运行时的 Linux 主机。文中实际执行的是容量计算和合成响应检查。启动命令与探针依据该版本文档核对，未在 GPU 服务器上运行。

## 先查入口，再查版本

```bash
image=vllm/vllm-openai:v0.35.0
docker pull "$image"
docker image inspect --format '{{.Config.Entrypoint}} {{.RepoDigests}}' "$image"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv
docker run --rm --gpus device=0 --entrypoint nvidia-smi "$image" -L
docker run --rm --gpus device=0 --entrypoint python "$image" -c '
import torch, vllm, sys
print(sys.version, vllm.__version__, torch.__version__, torch.version.cuda)
print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
print(torch.cuda.nccl.version())
'
```

官方 CUDA 服务镜像的入口是 `vllm serve`。若把 `nvidia-smi -L` 直接写在镜像后面，它会成为服务参数。预检用 `--entrypoint` 显式替换入口。核对宿主机所选 GPU 的 UUID 与容器内唯一可见的设备。若宿主机使用了设备分区或调度器分配，要改用获配的标识，不能假定编号 0 永远空闲。

| 核对项 | v0.35.0 Dockerfile 的构建默认值 | 在目标机上还要查什么 |
| --- | --- | --- |
| CUDA | 13.2.1 | PyTorch 编译针对的 CUDA 代际与宿主驱动支持范围 |
| Python | 3.14 | 镜像内解释器和自行安装的扩展是否匹配 |
| Ubuntu | 24.04 | 容器系统与挂载目录的读写权限 |
| NCCL | 2.31.2 | 实际加载的通信库，尤其是自建镜像和额外挂载 |

构建参数可被覆盖。[环境准备]({{base}}/project/inference-deployment/env-basics/)里拿开发分支做版本检查，和这里的发布标签不能混用。保留实际拉取的仓库摘要和容器内读数。`torch.version.cuda` 通常只到主次版本，不能据此反推出镜像所有组件的补丁号。宿主机的 `nvidia-smi` 显示驱动支持的 CUDA 版本，也无法代替容器内检测。

## 一条启动命令，哪些参数需要手动指定

```bash
docker run --rm --name qwen3-local --gpus device=0 \
  --shm-size=16g \
  --mount type=bind,src=/models/qwen3-8b,dst=/models/qwen3-8b,readonly \
  -v qwen3-vllm-cache:/root/.cache/vllm \
  -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:v0.35.0 \
  /models/qwen3-8b --served-model-name chat \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 16384
```

模型只读挂载。这里假定目录完整，含配置、分词器、模板和所有权重文件。若目录来自下载器的快照，先检查符号链接的目标在容器内是否同样可读。编译缓存单独使用命名卷，重启有机会复用，切换设备、形状、版本后需要重新检查。示例按默认用户的缓存路径挂载，若切换运行用户，同步调整路径和写权限。

Docker 这里选择独立的 `/dev/shm` 并给出 16 GiB 的示例上限。另一种做法是 `--ipc=host`，共享宿主机的 IPC 命名空间。二者择一，不把后者当作扩大独立共享内存的附加开关。端口只发布到宿主机回环地址。容器内的监听地址、宿主机发布地址、客户端使用的服务名，是三件不同的事。

{{fig:nvidia-single-args|五个启动参数。客户端传的是稳定别名 chat，容器读的是本地快照，16384 限制的是单条请求的总长度。}}

**长度与模型名。** `--served-model-name chat` 让客户端不必知道挂载位置。`--max-model-len` 未指定时由模型配置等因素推导。给定上限要容纳模板、系统消息、用户输入和输出预算。请求是在套用模板后计数，例如 16000 个输入位置再申请 512 个输出，已经超过这里的 16384。要控制输出预算或明确拒绝过长请求，不能指望服务自动删掉无关上下文。

**并行与缓存。** 本例用默认张量并行度 1。[该版本缓存配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py)中，未指定 `--gpu-memory-utilization` 时，启用扩展 KV 的路径取 1.0，其他路径取 0.92。这个比例约束执行器的设备内存预算，权重、激活等还要先占用其中一部分。1.0 不代表整张卡都拿去存 KV，也不保证未来临时分配永不失败。先用独占卡复测，再为外部工作负载留空间。

**批次与分块。** [get_batch_defaults](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)按设备和使用场景给出初值。例如在线服务在至少 160 GiB 的一档取 16384 个调度词元和 1024 条序列。另一档至少 70 GiB、排除 A100 和 GB10 的设备，初值是 8192 和 1024。其余普通 CUDA 路径的起点是 2048 和 256。模型类型、性能模式和显式参数还会改变结果。这里 2048 是一次调度的计算预算，启用分块预填充时，长提示可分多次完成。

## 启动的六处检查

{{fig:nvidia-single-startup|把启动拆成六处检查。不同执行路径会交错输出日志，扩展 KV 与普通路径的定容时机也可能不同。}}

1. **解析模型与参数。** 核对加载的快照、上下文上限、并行度和精度。旧脚本若用 `python -m vllm.entrypoints.openai.api_server`，该版本已在[旧入口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/api_server.py)标记弃用，迁移到 `vllm serve`。
2. **检查端口。** 宿主机发布端口失败和容器内应用绑定失败可能有相似报错。先看 Docker 是否已经创建容器，再查对应命名空间内的监听者。端口能连接也不表示模型已经准备好。
3. **加载权重。** 核对实际卡号、模型架构、权重格式和加载后的显存。若找不到分片，先在容器内核对文件清单与挂载路径。模型目录存在仍可能有断开的链接。
4. **预热与捕获。** 分开记录首次编译、图捕获和缓存复用后的耗时。可用 `--enforce-eager` 作诊断对照，恢复原配置后再测稳态。一次更快的启动不足以证明长期解码更快。
5. **检查 KV 预算。** 保留启动日志中的 `GPU KV cache size` 以及它采用的每请求长度。扩展 KV 路径会根据测得的可用内存调整预算。只从标称显存减模型文件大小，会遗漏运行时和其他占用。
6. **检查服务。** `/health` 用于存活探测，`/health_generate` 进一步检查各引擎进程当前的生成就绪状态。两者都不能替代带模板的实际请求。

## 长度上限减半，短请求能多放一倍吗

按 [Qwen3-8B 的配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)，有 36 层、32 个查询头、8 个键值头，头宽 128。以单卡、全层保留历史、键值都用 BF16 为例，每个位置需要 $2\times36\times8\times128\times2$ 字节。第一个 2 表示键和值，最后一个 2 表示每个数占两字节。这里不能把查询头数当作键值头数，也不能直接照搬另一个同为 8B 却只有 32 层的模型。

假设扣完权重、运行时与余量后有 59 GiB 专门留给 KV。为了单独看长度的影响，两次启动暂时固定这笔预算。每块取 64 个位置，假设没有前缀共享、投机预留或额外块开销。实际系统须以引擎报告的块大小和可用块数替换。

```python
from math import ceil

unit = 2 * 36 * 8 * 128 * 2
block = 64
pool = 59 * 1024**3 // (unit * block)
print("每位置 KiB", unit // 1024, "完整块数", pool)

def fits(limit, occupied):
    if not 0 < occupied <= limit:
        return None
    return pool // ceil(occupied / block)

for limit in (32768, 16384):
    print("上限", limit, "全部写满", fits(limit, limit),
          "每条 4096", fits(limit, 4096),
          "每条 4097", fits(limit, 4097))
assert fits(16384, 16512) is None
assert fits(32768, 4096) == fits(16384, 4096)
```
```output
每位置 KiB 144 完整块数 6712
上限 32768 全部写满 13 每条 4096 104 每条 4097 103
上限 16384 全部写满 26 每条 4096 104 每条 4097 103
```

两次启动中，若所有请求都恰好写到各自的长度上限，可以同时驻留的完整历史从 13 份变成 26 份。可是两边都运行同一批 4096 位置的请求，各自仍能放 104 份。再给每条历史加一个位置，每条要从 64 块变成 65 块，两个配置一起降到 103 份。发生变化的是实际占用的历史和块内余量。

[KV 管理器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py)按待处理的词元、已有块和前瞻需求等分配块。[调度器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py)默认还会在接纳请求前检查整段输入是否放得下。检查一份完整输入，不等于给它立即锁死全部未来输出。日志里的最大长度等效并发是容量换算，不能用来承诺实际吞吐。

做一次能推翻预测的验收。两次都跑同一批短请求，记录各自的真实可用块数、同时运行的序列数、等待队列和抢占次数。再把其中一条改成长输入，分别验证模板计数、输出预算和拒绝原因。若短请求的表现也变化了，先检查两次启动的图捕获、批参数和 KV 池是否真的相同，再查调度与前缀命中。

## 第一次请求，从探针到可见回答

{{fig:nvidia-single-request|先验存活与生成就绪，再查稳定别名，最后核对一条实际回答。}}

另开终端。前三次请求检查 HTTP 状态与模型列表。第四次明确要求一个很短的答案，并根据 [Qwen3 的模板说明](https://huggingface.co/Qwen/Qwen3-8B)关闭思考模式，避免短输出预算都用在推理过程上。问答内容仅用于功能冒烟。

```bash
(
set -eu
base=http://127.0.0.1:8000
for endpoint in health health_generate v1/models; do
  curl -fsS --max-time 30 -w '\nHTTP %{http_code}\n' "$base/$endpoint"
done
curl -fsS --max-time 60 "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"只回答数字，二加三等于多少？"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
)
```

先在 `/v1/models` 里核对确有 `chat`。响应成功后继续核对 `choices`、`finish_reason` 和用户可见正文。下面用四份合成响应测试验收函数。只有这条明确要求数字的探针才严格比较字符串，不要把它用作开放问答评委。

```python
def check(body):
    if body.get("model") != "chat":
        return "模型不符"
    choices = body.get("choices")
    if not choices:
        return "缺少候选"
    first = choices[0]
    if first.get("finish_reason") != "stop":
        return "检查停止原因"
    text = (first.get("message") or {}).get("content")
    return "通过" if isinstance(text, str) and text.strip() == "5" else "核对正文"

for reason, answer in [("stop", "5"), ("length", "5"), ("stop", "")]:
    choice = {"finish_reason": reason, "message": {"content": answer}}
    print(check({"model": "chat", "choices": [choice]}))
print(check({"model": "chat", "choices": []}))
```
```output
通过
检查停止原因
核对正文
缺少候选
```

探针只检验这条受控请求。换成工具调用时，合理的停止原因可以是 `tool_calls`，还要继续核实工具参数和业务结果。若服务提供流式输出，另测[事件分片与结尾]({{base}}/project/inference-deployment/stream-contract/)，避免完整回答在客户端被截短。

## 六类故障，分别做哪项对照

{{fig:nvidia-single-errors|容量、长度、并行度与端口通常能直接触发错误。模板差异还可能只在生成内容里暴露。}}

1. **可用 KV 内存不足。** 读到 `No available memory` 时先核对同卡进程、权重占用和执行器预算。若非 KV 占用已经超过预算，只缩短提示不会自动腾出装权重的空间。
2. **单条最长请求放不下。** 比较所需与可用 KV，先降低允许的最长请求做对照。若业务确实需要该长度，应改变容量或并行布局，不能静默截去文档末尾。
3. **超过模型推导上限。** 检查位置编码、模型与分词器配置。即使硬件有空间，也要用长输入回归验证模型对远处内容的利用，不能仅靠绕过长度检查。
4. **注意力头数无法分片。** 普通 Qwen3-8B 配置有 32 个查询头，分成 3 份不能整除。重新选择可用并行度，或者在支持的模型上测试按层切分。
5. **地址冲突。** 若宿主机 8000 已被使用，可以保持容器内监听 8000，只将发布改成 `-p 127.0.0.1:8001:8000`，同时修改客户端。只改容器内端口会破坏原映射。
6. **分词器或模板错配。** 保持消息、模板参数与生成提示完全一致，比对服务端 `/tokenize` 和本地快照产生的词元编号。接口返回的可能是编号，直接在文本中搜索特殊标记无法判定模板是否生效。若服务端报 400，先读响应详情，区分长度超限、模板缺失与字段不合法。

```bash
curl -fsS --max-time 30 http://127.0.0.1:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"只回答数字，二加三等于多少？"}],"chat_template_kwargs":{"enable_thinking":false}}'
docker logs --tail 100 qwen3-local 2>&1 | grep -Ei 'running|waiting|kv'
```

本机验收通过后再安排外部访问。[该版本的接口参数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/common/cli_args.py)明确指出，内置 API key 只覆盖部分路径。不要把所有管理、推理和健康接口一起暴露给外部客户端。由受控入口按需要转发，探针和监控使用内部通道。

## 下一步

单卡跑通之后，接下来的问题都是“一个实例装不下”或“一个实例不够快”：先把单机多卡与多机的并行配置、网络条件与检查点走完，见 [单机多卡与多机]({{base}}/project/inference-deployment/nvidia-multi/)；要上生产，看 [生产化]({{base}}/project/inference-deployment/nvidia-production/) 的镜像分层、探针与指标；要把吞吐与延迟调到位，看 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)。参数与指标口径的理论部分在 [部署清单与调参速查]({{base}}/project/llm-inference/deploy-checklist/) 与 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)；失败模式的系统整理在 [常见故障与排查]({{base}}/project/llm-inference/troubleshooting/)。
