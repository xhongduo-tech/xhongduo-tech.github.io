---
title: llama-server、批量推理与提示词缓存
summary: llama-server 用「槽位 + 统一 KV + 连续批处理」把 llama.cpp 变成 OpenAI 兼容服务：默认自动 4 个槽位、按 n_batch/n_ubatch 组批，cache_prompt 默认开启，用最长公共前缀复用 KV，只算新增后缀。
points:
  - 服务端接口与并发模型
  - 批量推理怎样组织
  - 提示词缓存与多轮对话
src: "[llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [server-context.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp) · [server.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server.cpp) · [common.h](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14.6
see_also: [llm-inference/cpu-path, llm-inference/gpu-backends, llm-inference/llama-spec, llm-inference/vllm-arch, llm-inference/llama-vs-vllm, inference-deployment/case-studies, inference-deployment/edge-hybrid, inference-deployment/edge-llamacpp]
tags: [llama-server, 并发, 连续批处理, 提示词缓存, OpenAI API]
---

## 把 GGUF 变成本地 API

`llama-server` 是 llama.cpp 仓库里的 HTTP 服务（源码在 `tools/server/`）。它对外提供原生接口与 OpenAI 兼容接口，对内把并发请求拆成槽位、把多个槽位的 token 拼成一次 `llama_decode`，并用提示词缓存复用多轮对话里不变的前缀。这一页回答三个问题：它对外给什么接口、并发模型是什么；一次 decode 的批是怎么拼出来的；提示词缓存怎么命中、边界在哪。

## 接口：原生与兼容层

`tools/server/README.md` 的 API 目录里，常用入口是：

- **OpenAI 兼容**：`POST /v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/embeddings`、`GET /v1/models`；另有 Anthropic 兼容的 `POST /v1/messages`（README:1422-1962）。
- **原生**：`POST /completion`（提示词补全，支持 `cache_prompt`、`n_cache_reuse`、`id_slot`）、`/tokenize`、`/detokenize`、`/apply-template`、`/embedding`、`/reranking`、`/infill`（代码填充）、`/health`、`/props`。
- **运维**：`GET /slots` 看每槽进度与速度（默认开启，`--slots/--no-slots`）、`GET /metrics` 输出 Prometheus 指标（`--metrics` 开启）、`POST /slots/{id}?action=save|restore|erase` 需要 `--slot-save-path`。
- **多模型路由**：`GET/POST /models`、`/models/load`、`/models/unload` 等（README:2172 起），把多个模型挂在一个服务后面。

默认监听 `127.0.0.1`，端口默认 **9931**（`common/common.h:675`、`701`；README 的端口段与源码一致）。对外暴露到网络前请显式设置 `--host` 并加一层鉴权/网关，默认只监听本机。

## 并发模型：槽位、统一 KV 与连续批处理

{{fig:llama-server-slots|一个 decode 步的循环：HTTP 线程收请求 → 队列 → 槽位 → 拼 common_batch → llama_decode 读统一 KV 并流式回传。}}

并发相关的实现事实：

- **槽位（slot）**：每个槽位是一路独立的生成状态。`-np / --parallel` 默认是 `-1`（auto），`server.cpp:156-161` 把它解析成 **`n_parallel = 4` 并打开 `kv_unified = true`**；encoder-decoder 模型强制 `n_parallel = 1`（152-153 行）。
- **统一 KV 缓冲**：`--kv-unified` 让所有槽位共享一块 KV 池（默认在 auto 槽位数下开启）；`--kv-unified-per-slot N` 可以给每槽位设上限，未给 `-c` 时 KV 池按 `n_parallel × N` 分配（README:167-176）。每个槽位可用上下文由 `n_ctx_slot()` 决定：`llama_n_ctx_seq()`，再受 `kv_unified_per_slot` 与模型训练上下文 `n_ctx_train` 截断（`server-context.cpp:5482-5492`）。
- **连续批处理（continuous batching）**：`-cb / --cont-batching` **默认开启**（`common/common.h:606`），`-nocb` 关闭。新请求到来时，只要存在空闲槽位就填进去，不必等当前批跑完。
- **槽位调度**：队列里的任务按提示词相似度挑槽位，`-sps / --slot-prompt-similarity` 默认 0.10（README:259；`server-slot-sched.cpp:986-1035`），相似度高的优先复用同一槽位的缓存。
- **池满时的退路**：`--kv-unified-preempt` 默认开启（README:176），统一 KV 不够时暂停最新请求、稍后重算，而不是直接失败。

### 一次 decode 的批怎么拼

`update_slots()`（`tools/server/server-context.cpp:3836`）在每个 decode 步收集所有活跃槽位的 token，组成一个 `common_batch` 提交给 `llama_decode`：

- `n_batch` 是**逻辑**最大批大小，默认 2048；`n_ubatch` 是**物理**最大批大小，默认 512（`common/common.h:489-490`；`llama-context.cpp:4906-4907`）。
- 长提示词按 `n_ubatch` 切块，每块最多 512 个 token；每个活跃槽位每步贡献的解码 token 只有 1 个，与其它槽位的解码 token 可以放进同一个 batch（`can_batch_with`，server-context.cpp:596）。
- 槽位数少、上下文短时，大量预算花在预填充分块上；槽位多时，每步以解码 token 为主。这决定了同一台机器上「单请求最快」与「多请求总吞吐最高」要用不同的 `-np` / 上下文配置。

{{fig:llama-server-batching|两个槽位的 12 步：槽位 0 的长 prompt 被切成 P1–P3 与另一个槽位的解码 token 同批提交（D = 解码 token）。}}

## 提示词缓存：只算后缀

`cache_prompt` 默认开启（`common/common.h:682`；`--no-cache-prompt` 关闭）。命中逻辑很直接：

1. 新请求的 token 序列与槽位里保存的 `slot.prompt.tokens` 求**最长公共前缀**：`n_past = slot.prompt.tokens.get_common_prefix(input_tokens)`（`server-context.cpp:4440-4442`）；
2. 前缀部分的 KV 保留，只把后缀 `tokens[n_past:]` 送进 `llama_decode`；
3. 生成结束后，槽位的 prompt 会带上新问题与回答，下一轮继续从这个更长前缀出发。

{{fig:llama-server-prefix-cache|多轮对话的复用：绿色是命中缓存不重算的前缀，蓝色是本轮新预填充的 token；轮数越多，新算占比越小。}}

工程细节与边界：

- **LRU 缓存与磁盘缓存**：`--cache-ram` 默认 8192 MiB 的内存提示词缓存(README:170)；空闲槽位在换任务时也会存入缓存（`--cache-idle-slots`，README:175）。`--cache-disk PATH` 是实验特性：被 RAM 缓存淘汰的提示词落盘，重启后还能用；加载要求至少 25% 的提示词命中，且匹配长度比槽位/RAM 里最好的多 `--cache-disk-min-tokens`（默认 1024）个 token（README:358-372）。
- **非前缀复用**：`--cache-reuse N`（默认 0 关闭）允许用 KV shifting 复用提示词中**非前缀**的匹配块，块长至少 N 个 token（README:233；arg.cpp:3770-3780）。它依赖提示词缓存开启，并且对共享槽位等场景有额外限制（警告并忽略）。
- **上下文检查点**：`-ctxcp / --ctx-checkpoints` 默认每槽位 32 个检查点、最小间距 8192 token（`-cms`，README:168-169），用于 SWA 等场景下回退与复用。
- **无状态请求**：服务器把部分请求当作无状态（如某些决策/rerank 路径），此时不会复用缓存（`is_stateless()` 条件，server-context.cpp:4440）。
- **确定性提醒**：README 明确写着，使用 `cache_prompt` 时因为批大小不同，logits **不保证逐位一致**（prompt 处理与逐 token 生成、不同 batch 大小之间都可能差一点），所以输出可能不可复现（README:651）。需要确定性时用温度 0 并用固定批处理设置验证。

## 自己算一遍：多轮对话省了多少 prefill

假设系统提示词 1024 token，三轮对话依次是用户 512、助手 200、用户 128、助手 180、用户 100（共 2144 token 的最终上下文）。没有缓存时每轮都要重算整个 prompt；有前缀缓存时每轮只算新增部分：

```python
system = 1024
turns = [(512, 200), (128, 180), (100, 0)]   # 每轮 (用户新增, 助手回答)

prompts = []
p = system
for u, a in turns:
    p += u
    prompts.append(p)
    p += a

no_cache = 0
prev = 0
for i, p in enumerate(prompts, 1):
    new = p - prev
    no_cache += p
    print(f"第 {i} 轮：prompt {p:4d} tokens，复用前缀 {prev:4d}，新预填充 {new:4d}")
    prev = p

print(f"无缓存总 prefill = {no_cache} tokens")
print(f"有前缀缓存   = {prompts[-1]} tokens（只算最终一轮的新增累计）")
print(f"省下 {no_cache - prompts[-1]} tokens，占 {1 - prompts[-1] / no_cache:.1%}")
```

```output
第 1 轮：prompt 1536 tokens，复用前缀    0，新预填充 1536
第 2 轮：prompt 1864 tokens，复用前缀 1536，新预填充  328
第 3 轮：prompt 2144 tokens，复用前缀 1864，新预填充  280
无缓存总 prefill = 5544 tokens
有前缀缓存   = 2144 tokens（只算最终一轮的新增累计）
省下 3400 tokens，占 61.3%
```

## 接口之外的几个开关

- **KV 量化与 Flash Attention**：`-ctk/-ctv` 选 KV 类型（默认 f16），V 量化需 FA（`llama-context.cpp:680-684`）；`-fa` 默认 auto。
- **并行与线程**：`--threads-http` 控制 HTTP 请求处理线程（`common.h:680` 默认 -1）；`-t / -tb` 控制计算线程（见 [CPU 推理路径]({{base}}/project/llm-inference/cpu-path/)）。
- **投机解码**：`--spec-type` 与草稿模型参数由 `llama-server` 透传，见 [llama.cpp 里的投机解码]({{base}}/project/llm-inference/llama-spec/)。
- **监控**：`GET /metrics` 里与并发/缓存相关的指标包括 `llamacpp:n_busy_slots_per_decode`、`llamacpp:prompt_cache_disk_*`（README:1311-1324）；超时、队列与每槽状态用 `/slots`。

## 常见误区

1. **以为 `-np 4` 就是把上下文切成 4 份。** 在统一 KV（默认 auto 槽位下开启）里所有槽位共享同一块 KV 池；每槽可用上下文由 `n_ctx_slot()` 与 `--kv-unified-per-slot` 决定。
2. **以为开了 `cache_prompt` 输出逐位可复现。** README 明确说批大小变化会让 logits 不保证一致。
3. **以为提示词缓存只能命中完整前缀。** `--cache-reuse` 可以做非前缀匹配块的复用（默认关闭）；`--cache-disk` 能把缓存落盘跨重启。
4. **拿 llama-server 当 vLLM 的高并发替代。** 它默认只有 4 个槽位、没有分页 KV 与前缀哈希树；高并发吞吐场景看 [选型页]({{base}}/project/llm-inference/llama-vs-vllm/)。
5. **在公网直接 `--host 0.0.0.0`。** 默认监听 127.0.0.1 是有意为之。

下一步：[llama.cpp 里的投机解码]({{base}}/project/llm-inference/llama-spec/) 看 llama-server 的 `--spec-type` 如何接上草稿模型与 DSpark。
