---
title: 一次请求的完整生命周期
summary: 从文本进来到 token 流出去只有四个阶段：排队、预填充、解码、收尾；「首字慢」和「后面慢」是两个不同的病，必须分开治。
points:
  - 分词与提示词模板：文本怎样变成 token id
  - 预填充阶段：一次前向算完所有提示词的 KV
  - 解码阶段：每步一个 token，为什么这一步最贵
  - 采样、停止条件与流式返回
  - 排队、批处理与请求结束后的显存回收
src: "[vLLM 引擎核心源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) · [增量去分词器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/detokenizer.py) · [采样参数定义](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py) · [请求状态与结束原因](https://github.com/vllm-project/vllm/blob/main/vllm/v1/request.py)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/metrics, llm-inference/roofline, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/sampling]
tags: [生命周期, 预填充, 解码, 去分词, 流式]
---

## 一个具体问题：为什么「首字慢」和「后面慢」必须分开治

用户抱怨「模型很慢」，这句话至少对应两种完全不同的故障：

- 第一个字要等很久，后面哗哗地出来——瓶颈在**排队和预填充**。
- 第一个字很快，后面一个字一个字地憋——瓶颈在**解码每一步的时间**。

两个阶段卡在不同的资源上：预填充一次算完整段提示词，算力是瓶颈；解码每步只算一行、却要把全部权重和全部 KV 读一遍，带宽是瓶颈。优化手段几乎不重叠，所以先把这四个阶段拆清楚。

{{fig:lifecycle-phases|一次请求的四个阶段：排队不花算力却决定首字延迟，预填充一次前向算完提示词，解码每步一个 token，收尾回收显存。}}

一条请求花的时间可以写成：

$$T_{\text{总}} = T_{\text{排队}} + T_{\text{预填充}} + N_{\text{输出}} \times T_{\text{每步}}$$

后面所有优化，要么缩短其中一项，要么把某一项挪到别处算（分块预填充、PD 分离、投机解码都是在这个式子上动刀）。

## 阶段零：文本怎样变成 token id

这一步发生在 **API 进程**，不在引擎里。vLLM 的做法是：先用 chat template 把 `messages` 渲染成一段字符串，再交给分词器编码成 token id，然后才把 token id 送进引擎核心进程。引擎内部从头到尾只认 token id。

两个容易踩的坑：

1. **模板错了不会报错，只会静默变差。** 训练时用哪种模板，推理时就必须用哪种。少一个换行、错一个特殊 token，模型仍然会说话，但质量会掉，而且很难查。
2. **跳过初始化分词器就不能用停止字符串。** vLLM 提供 `--skip-tokenizer-init`，让客户端自己分词、接口只收 token id。这时 `stop` 字符串没法用——`vllm/sampling_params.py` 里明确写着这种情况要改用 `stop_token_ids`，因为停止字符串要在去分词之后的文本里匹配。

## 阶段一：排队

调度器每一步从等待队列里取请求。排队本身不花算力，但整段时间都算在首字延迟里。

2026-12 的 main 分支里还有一个更靠前的闸门：`vllm/v1/engine/admission_control.py`。它让多个 API 进程共享一组无锁计数器，每个进程只写自己独占的槽位，槽位按 64 字节缓存行对齐（`CACHE_LINE_BYTES = 64`）以避免伪共享；读者把所有槽位求和，得到当前在跑的请求数。意义在于把「拒绝」和「排队」分开：超限的请求在进引擎之前就被挡掉，而不是在调度器里排一条长队。

## 阶段二：预填充

{{fig:lifecycle-prefill-decode|预填充与解码的对照：预填充的查询行数等于提示词长度，一次写 N 行 KV；解码每步只有一行查询，每步多写一行 KV。}}

预填充做三件事：读一遍全部权重、算 $2 \cdot P \cdot N$ 次浮点运算（$P$ 是参数量，$N$ 是提示词长度）、把 $N$ 行 KV 写进显存。它是**算力受限**的：矩阵乘的规模很大，权重只读一遍。

这一步结束才产出第一个 token，所以它是首字延迟的主要组成部分。提示词越长，这一步越久——长上下文场景里，预填充时间会超过后面所有解码步的总和。

## 阶段三：解码循环

解码每一步只前进一个 token，但要把全部权重和这个请求的全部 KV 重新读一遍。它是**带宽受限**的：算得很少，读得很多。

引擎主循环在 `vllm/v1/engine/core.py` 的 `EngineCore.step()`（第 700 行起），四步：

1. `self.scheduler.schedule(...)`：组批、算 token 与显存预算；
2. `self.model_executor.execute_model(scheduler_output, non_block=True)`：下发一次前向，立刻拿到一个 future，不阻塞；
3. `self._wait_for_output(future)`：等待期间还能继续处理新来的请求；
4. `self.scheduler.update_from_output(...)`：把新 token 写回请求、判断是否结束、回收显存。

`run_busy_loop()` 把这个 `step()` 包成死循环。采样在 worker 进程里完成（`sample_tokens`）；如果开了结构化输出，语法掩码由调度器先算好（`get_grammar_bitmask`）再传下去。

{{fig:lifecycle-loop|三个进程的分工与一次 step 的四步：调度、执行、采样、输出回传，然后回到第一步。}}

!!! hint "「一步」不是「一个请求」"
    一步是整个批的一次前向。批里所有请求在这一步各前进一个 token（开了投机解码就各前进好几个）。所以批越大，单个请求每步越慢，但整批的吞吐越高——这就是连续批处理的收益来源。

## 阶段四：去分词、停止条件与流式返回

新 token 出来之后还要变回文字。vLLM 用 `IncrementalDetokenizer.update()`（`vllm/v1/engine/detokenizer.py` 第 142 行）做两件事：把新 token 拼进文本、检查停止字符串。

这里有一个容易被忽略的实现细节：为了不把停止串漏给客户端，必须**憋住最后几个字符**再发。代码里是 `stop_buffer_length = max(len(s) for s in stop) - 1`（同文件第 134 行）。也就是说，停止串越长，流式输出被推迟得越多。

{{fig:lifecycle-stream|增量去分词的三个动作：拼进缓冲、查停止串、把能确定的部分发给客户端；停止串越长，缓冲里憋住的字符越多。}}

另外两个参数也在这里生效：`min_tokens` 之前的 token 不参与停止串匹配（`stop_check_offset`，第 182 行）；`include_stop_str_in_output` 决定停止串本身是否进输出。

请求结束时，状态机给出原因。`vllm/v1/request.py` 里定义了 `FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`（第 457–462 行），再映射成 OpenAI 风格的 `finish_reason`：`stop` / `length` / `abort` / `error` / `repetition`。其中 `repetition` 是这一版里为「模型陷入重复循环」新增的结束原因，值得注意——它意味着引擎可以在客户端不知情的情况下主动掐掉一次输出。

## 阶段五：收尾与显存回收

请求结束后，它占的 KV 块回到块池，交给下一个请求复用。但「结束」不等于「立刻可用」：被共享前缀引用的块要等引用计数归零，回池的块也可能被淘汰策略清掉。细节在 [PagedAttention]({{base}}/project/llm-inference/paged-attention/) 一页展开。

## 把时间账算一遍

下面这段代码把四个阶段代入公式，并演示停止串缓冲怎么影响流式输出：

```python
def timeline(queue_ms, prefill_ms, decode_steps, step_ms):
    """一条请求的时间线：排队 + 预填充 + 解码步数 × 每步。"""
    ttft = queue_ms + prefill_ms
    e2e = ttft + decode_steps * step_ms
    return ttft, step_ms, e2e

ttft, tpot, e2e = timeline(queue_ms=120, prefill_ms=180, decode_steps=256, step_ms=12)
print(f"TTFT {ttft} ms，TPOT {tpot} ms，端到端 {e2e} ms")
print(f"预填充占 TTFT 的 {180 / ttft:.0%}，解码占端到端的 {256 * 12 / e2e:.0%}")

for batch in (1, 8, 32):
    step = 12 + 0.4 * batch          # 每步时间随批大小上升（示例系数）
    print(f"批 {batch:2d}：每步 {step:.1f} ms，吞吐 {batch / step * 1000:.0f} token/s")
```

```output
TTFT 300 ms，TPOT 12 ms，端到端 3372 ms
预填充占 TTFT 的 60%，解码占端到端的 91%
批  1：每步 12.4 ms，吞吐 81 token/s
批  8：每步 15.2 ms，吞吐 526 token/s
批 32：每步 24.8 ms，吞吐 1290 token/s
```

```python
def stream_with_stop(tokens, stop):
    """模拟增量去分词：保留最后 len(stop)-1 个字符不发出，直到确认没有停止串。"""
    hold = len(stop) - 1
    buf, out = "", ""
    for tok in tokens:
        buf += tok
        if stop in buf:
            return out + buf[:buf.index(stop)], True
        if not hold:
            out, buf = out + buf, ""
        elif len(buf) > hold:
            out, buf = out + buf[:-hold], buf[-hold:]
    return out + buf, False

text, hit = stream_with_stop(["今天", "天气", "真", "好", "###", "明天"], "###")
print(f"输出：{text}；命中停止串：{hit}")
print(f"缓冲长度：{len('###') - 1} 个字符（停止串长度 - 1）")
```

```output
输出：今天天气真好；命中停止串：True
缓冲长度：2 个字符（停止串长度 - 1）
```

## 常见误区

1. **把首字慢归因于解码。** 首字延迟 = 排队 + 预填充，解码再快也救不了它。
2. **开了 `--skip-tokenizer-init` 还用停止字符串。** 这时只能用 `stop_token_ids`。
3. **以为流式每一步都立刻吐字。** 停止串缓冲会憋住最后几个字符，停止串越长越明显。
4. **以为请求一结束显存就可用。** 共享前缀的引用计数没归零之前，块不能被别的请求独占。
5. **把「一步」当成「一个请求」。** 一步是整批的一次前向，这是理解吞吐与延迟取舍的前提。

下一步：[指标与 SLA]({{base}}/project/llm-inference/metrics/) 把这四个阶段映射成 TTFT、TPOT、ITL 和吞吐。
