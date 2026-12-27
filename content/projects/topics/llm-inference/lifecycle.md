---
title: 一次请求的完整生命周期
summary: 发出一次请求，模型何时采出第一个 token，客户端何时看见第一个字？从排队、预填充走到增量去分词，复算解码步数和跨块停止串的等待。
points:
  - 分词与提示词模板：文本怎样变成 token id
  - 预填充阶段：一次前向算完所有提示词的 KV
  - 解码阶段：每步一个 token，为什么这一步最贵
  - 采样、停止条件与流式返回
  - 排队、批处理与请求结束后的显存回收
src: "[vLLM 引擎核心源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) · [增量去分词器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/detokenizer.py) · [采样参数定义](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py) · [请求状态与结束原因](https://github.com/vllm-project/vllm/blob/main/vllm/v1/request.py) · [准入计数器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/admission_control.py) · [分块预填充](https://docs.vllm.ai/en/latest/configuration/optimization/)"
verified: 2026-12-23
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [llm-inference/metrics, llm-inference/roofline, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/sampling]
tags: [生命周期, 预填充, 解码, 去分词, 流式]
---

## 先找出第一个 token 在哪里

同一个请求，引擎在第 300 ms 采出首个 token，浏览器却在第 500 ms 才显示文字。后面多出的 200 ms 可能出在去分词、停止串缓冲、代理合并或客户端渲染。如果只有客户端首字延迟，无法据此认定是预填充变慢。

{{fig:lifecycle-phases|以普通自回归请求为例。预填充最后一个位置已经给出用于首个 token 的分布。输出 N 个 token 后，引擎通常只多做 N−1 次单步解码。}}

先定义一条便于核对的基线。只有一个请求，使用因果解码器，无投机解码，提示词非空，输出 $N\geq1$ 个采样结果，计入使生成结束的 token。把首个 token 的采样计入预填充，把后续步骤之间的等待计入相邻两次采样的间隔：

$$T_{\text{末次采样}}=T_{\text{排队}}+T_{\text{预填充含首采样}}+\sum_{i=2}^{N}\Delta t_i.$$

计时从进入引擎队列开始。只输出一个 token 时，求和为空。若从用户点击发送算到最后一段内容可见，还需加入口处理和传输，并区分首个采样结果、首个可见字符与结束事件。输出被停止规则裁掉时，采样次数与展示长度还可能不同。

## 阶段零：文本怎样变成 token id

这一步发生在 **API 进程**，不在引擎里。vLLM 的做法是：先用 chat template 把 `messages` 渲染成一段字符串，再交给分词器编码成 token id，然后才把 token id 送进引擎核心进程。这里讨论纯文本路径，多模态输入还可能带图像特征等额外数据。

两个容易踩的坑：

1. **模板错了不会报错，只会静默变差。** 训练时用哪种模板，推理时就必须用哪种。少一个换行、错一个特殊 token，模型仍然会说话，但质量会掉，而且很难查。
2. **跳过初始化分词器就不能用停止字符串。** vLLM 提供 `--skip-tokenizer-init`，让客户端自己分词、接口只收 token id。这时 `stop` 字符串没法用——`vllm/sampling_params.py` 里明确写着这种情况要改用 `stop_token_ids`，因为停止字符串要在去分词之后的文本里匹配。

## 阶段一：排队

调度器每一步从等待队列里取请求。排队本身不花算力，但整段时间都算在首字延迟里。

某些版本还有一个更靠前的准入环节：`vllm/v1/engine/admission_control.py`。它让多个 API 进程共享一组无锁计数器，每个进程只写自己独占的槽位，槽位按 64 字节缓存行对齐（`CACHE_LINE_BYTES = 64`）以避免伪共享；读者把所有槽位求和，得到当前在跑的请求数。意义在于把「拒绝」和「排队」分开：超限的请求在进引擎之前就被挡掉，而不是在调度器里排一条长队。

## 阶段二：预填充

{{fig:lifecycle-prefill-decode|预填充与解码的对照：预填充的查询行数等于提示词长度，一次写 N 行 KV；解码每步只有一行查询，每步多写一行 KV。}}

对稠密模型的大矩阵乘，常用 $2PN$ 估算一次预填充的浮点运算，$P$ 表示参与计算的权重数，此处 $N$ 表示待处理的提示词长度。它忽略了注意力的二次项和其他开销。长提示词通常有较好的权重复用，容易受计算能力限制。若命中前缀缓存，要先排除已经复用的部分；若启用分块预填充，处理可能跨多个调度轮次，直到最后一块完成才得到首个输出。

## 阶段三：解码循环

普通解码把上次采样的 token 作为输入，追加相应 KV，再采下一个 token。对小批量稠密模型，加载权重往往占主导；长上下文还要考虑读取历史 KV 的代价。滑窗、稀疏访问和量化都会改变这笔账。

引擎主循环在 `vllm/v1/engine/core.py` 的 `EngineCore.step()`，沿普通同步调度路径看四步：

1. `self.scheduler.schedule(...)`：组批、算 token 与显存预算；
2. `self.model_executor.execute_model(scheduler_output, non_block=True)`：下发一次前向，立刻拿到一个 future，不阻塞；
3. `self._wait_for_output(future)`：等待期间还能继续处理新来的请求；
4. `self.scheduler.update_from_output(...)`：把新 token 写回请求、判断是否结束、回收显存。

`run_busy_loop()` 把这个 `step()` 包成死循环。采样在 worker 进程里完成（`sample_tokens`）；如果开了结构化输出，语法掩码由调度器先算好（`get_grammar_bitmask`）再传下去。

{{fig:lifecycle-loop|三个进程的分工与一次 step 的四步：调度、执行、采样、输出回传，然后回到第一步。}}

!!! hint "看每个请求的进度，而非调度轮次"
    同一批中，一个请求可能仍在处理提示词，另一个只采一个 token，开启投机解码的请求还能一次确认多个 token。把调度次数乘批量，通常得不到最终传给用户的 token 数。

## 阶段四：去分词、停止条件与流式返回

新 token 出来之后还要变回文字。vLLM 用 `IncrementalDetokenizer.update()`（`vllm/v1/engine/detokenizer.py`）做两件事：把新 token 拼进文本、检查停止字符串。

这里有一个容易被忽略的实现细节：配置了非空停止字符串并要求从输出剔除时，需要暂存末尾可能构成停止串的字符。代码里是 `stop_buffer_length = max(len(s) for s in stop) - 1`。长度按字符串字符数计，停留多久则取决于后续分块何时到达。

{{fig:lifecycle-stream|增量去分词的三个动作：拼进缓冲、查停止串、把能确定的部分发给客户端；停止串越长，缓冲里憋住的字符越多。}}

另外两个参数也在这里生效：`min_tokens` 之前的 token 不参与停止串匹配（`stop_check_offset`）；`include_stop_str_in_output` 决定停止串本身是否进输出。

请求结束时，状态机给出原因。`vllm/v1/request.py` 里定义了 `FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`，再映射成 OpenAI 风格的 `finish_reason`：`stop` / `length` / `abort` / `error` / `repetition`。其中 `repetition` 是这一版里为「模型陷入重复循环」新增的结束原因，值得注意——它意味着引擎可以在客户端不知情的情况下主动掐掉一次输出。

## 阶段五：收尾与显存回收

请求结束后，它占的 KV 块回到块池，交给下一个请求复用。但「结束」不等于「立刻可用」：被共享前缀引用的块要等引用计数归零，回池的块也可能被淘汰策略清掉。细节在 [PagedAttention]({{base}}/project/llm-inference/paged-attention/) 一页展开。

## 把时间账算一遍

以相同首 token 时间，对比输出 1、2、256 个 token 的三条合成请求。去掉排队前的开销，假设解码步长恒定。只有一个输出时，平均间隔没有定义，不能在统计时当作 0 ms。

```python
def timeline(n, queue_ms=120, prefill_ms=180, step_ms=12):
    if n < 1:
        raise ValueError("需要至少一次采样")
    first = queue_ms + prefill_ms
    last = first + (n - 1) * step_ms
    gap = None if n == 1 else (last - first) / (n - 1)
    return first, last, gap

for n in (1, 2, 256):
    print(n, "次采样，首个、末个、平均间隔（ms）", timeline(n))
assert timeline(1) == (300, 300, None)
assert timeline(256)[1] - timeline(1)[1] == 255 * 12
```

```output
1 次采样，首个、末个、平均间隔（ms） (300, 300, None)
2 次采样，首个、末个、平均间隔（ms） (300, 312, 12.0)
256 次采样，首个、末个、平均间隔（ms） (300, 3360, 12.0)
```

### 把停止串拆到三个分块里

下面的输入已经是去分词后的文本块。令 `###` 跨三次回调到达。规则是匹配到了就丢弃停止串及之后的内容，没匹配到就暂存最后两个字符。与真实引擎相比，这里只有一个停止串，不处理最小生成长度。

```python
def stream(chunks, stop):
    assert stop
    pending = ""
    sent = []
    for ms, piece in chunks:
        pending += piece
        hit = pending.find(stop)
        cut = hit if hit >= 0 else max(0, len(pending) - len(stop) + 1)
        if cut:
            sent.append((ms, pending[:cut]))
        if hit >= 0:
            return sent, True
        pending = pending[cut:]
    if pending:                    # 正常结束前必须冲刷残留文本
        sent.append((ms, pending))
    return sent, False

chunks = [(300, "天"), (312, "晴#"), (324, "#"), (336, "#后文")]
print(stream(chunks, "###"))
print(stream(chunks[:3], "###"))
assert stream([(10, "天晴###后文")], "###") == ([(10, "天晴")], True)
assert stream([(10, "天晴!")], "!") == ([(10, "天晴")], True)
```

```output
([(312, '天'), (324, '晴')], True)
([(312, '天'), (324, '晴'), (324, '##')], False)
```

完整流在 300 ms 已经有「天」，客户端最早在 312 ms 才看见。若每个分块各查一次停止串，三个井号都可能漏出去。反过来，若传输正常结束于 324 ms，两个井号还不是停止串，必须原样保留。断线时不能擅自当作正常结束，如何区分完整的终止事件见[流式交付]({{base}}/project/inference-deployment/stream-contract/)。

## 常见误区

1. **把首字慢归因于解码。** 先对齐入队、首个采样和首个可见文本三个时间戳。
2. **开了 `--skip-tokenizer-init` 还用停止字符串。** 这时只能用 `stop_token_ids`。
3. **以为流式每一步都立刻吐字。** 停止串缓冲会憋住最后几个字符，停止串越长越明显。
4. **以为请求一结束显存就可用。** 共享前缀的引用计数没归零之前，块不能被别的请求独占。
5. **把「一步」当成「一个请求」。** 一步是整批的一次前向，这是理解吞吐与延迟取舍的前提。

下一步：[指标与 SLA]({{base}}/project/llm-inference/metrics/) 把这四个阶段映射成 TTFT、TPOT、ITL 和吞吐。
