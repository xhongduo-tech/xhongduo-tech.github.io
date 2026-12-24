---
title: deepseek-recipe 与 token 编解码对齐
summary: DeepInfer 只吃 token ids，协议解析、模板渲染、流式拼装都在 deepseek-recipe 里。所以两边的分词必须完全一致：官方做法是渲染时记下特殊 token 的字节区间、按拼写取 id，区间之间用不含 added vocabulary 的词表编码——正文里写的 </think> 只能是普通文本。对齐靠三个检查点：分词器断言、模板版本绑定、缓存身份三元组。
points:
  - 为什么分词与模板必须与官方 API 对齐
  - 编解码对齐怎么做，怎么验证
src: "[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) · [部署 Q&A · DeepSeek Recipe](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) · [tokenizer.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/hugging_face/tokenizer.py) · [eval/common/encoder.py](https://github.com/deepseek-ai/DeepInfer/blob/main/eval/common/encoder.py) · [V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)"
verified: 2026-12-23
updated: 2026-12-23
ran: Python 3.14
see_also: [llm-inference/deepinfer-overview, llm-inference/deepinfer-model, llm-inference/deepinfer-runtime, llm-inference/deepinfer-vs-vllm]
tags: [deepseek-recipe, 分词, 提示模板, 防注入, 流式解析]
---

## 接缝只有一样东西

Q&A 里对分工的表述很干脆：DeepInfer 是引擎，吃的是 token ids、出的是 token 流；协议转换、prompt 渲染、输出解析全在 **deepseek-recipe** 里（Rust 实现 + Python 绑定）。所以整条链路是七个阶段：

{{fig:deepinfer-recipe-pipeline|七段链路：协议请求 → 会话 → 渲染 → token ids → DeepInfer → token 流 → 事件流；DeepInfer 只做中间两段，两头归 recipe 与编码器。}}

这条接缝上只传一样东西：**token ids**（外加图像 token 占位）。既然传的是整数，接缝两端的分词就必须逐 token 一致——差一个 token，模型看到的输入就变了，而引擎不会报错。

DeepInfer 这一侧的编码来源有两处，用途不同：测试与评测用 checkpoint 自带目录里的 `encoding/encoding.py`，由 `eval/common/encoder.py::load_encoder` 按文件路径导入（文件不存在直接 `SystemExit`）；生产用 deepseek-recipe，声明与官方 API 的处理逻辑完全一致，支持 V4 与 V4.1 两套模板。引擎内部另有一层 `get_hf_tokenizer`，只负责把 HF 的 tokenizer 文件加载并钉死 BOS/PAD 策略。

## recipe 做什么

三件事，全部与官方 API 对齐：

1. **请求归一**：把 Chat Completions API、Responses API、Messages API 三种协议统一转成同一种 `Conversation`，再共用一套模型模板与编码逻辑，为指定模型版本生成 prompt 与 token 序列。
2. **渲染**：`render_conversation` 返回 prompt 文本、`special_ranges`（显式插入的特殊 token 的字节区间）以及图像源。
3. **输出解析**：把模型输出的 token 流解析成事件——正文、推理内容、工具调用——再转成各协议的流式响应。请求转换、prompt 编码、输出解析都在 Rust 里做。

这里最关键的一个设计在第二步：**渲染器不只给字符串，还给「哪几段是特殊 token」的字节区间**。有了区间，编码就能分段做。

## 防注入：区间之外只能当普通文本

{{fig:deepinfer-recipe-injection|防注入：同一个用户正文，整串编码会把 </think> 拼写当控制 token（上），分段编码只把它当普通文本（下）。}}

Q&A 的原话是：构建 prompt 时把显式插入的特殊 token 与它们的位置记下来，编码时直接映射到对应 token id，**普通文本用基础词表编**；用户输入、工具结果、工具调用参数里出现的 `<｜User｜>`、`<｜image｜>` 这类字符串会被编成普通 token 序列，防止文本注入控制 token 影响模型行为。

用最朴素的玩具分词器把这个差别跑出来：

```python
SPECIALS = {
    '<｜begin▁of▁sentence｜>': 0,
    '<｜User｜>': 9001,
    '<｜Assistant｜>': 9002,
    '</think>': 9003,
    '｜DSML｜': 9004,
}

def encode_plain(text):
    # 基础词表：这里用 UTF-8 字节当 token，只为把「正文不许触发特殊 token」显式化
    return [300 + b for b in text.encode()]

def encode_whole(text):
    # 整串编码：整段文本都可能命中特殊 token 拼写（added vocabulary 全程打开）
    out, buf, i = [], '', 0
    while i < len(text):
        hit = next((t for t in SPECIALS if text.startswith(t, i)), None)
        if hit:
            out += encode_plain(buf)
            buf = ''
            out.append(SPECIALS[hit])
            i += len(hit)
        else:
            buf += text[i]
            i += 1
    return out + encode_plain(buf)

body = '请解释 </think> 这个标签'
turn = [('<｜User｜>', True), (body, False), ('<｜Assistant｜>', True)]

def encode_segmented(parts):
    # 分段编码：渲染时记下的特殊区间按拼写取 id，区间之间用基础词表编
    out = []
    for text, is_special in parts:
        out += [SPECIALS[text]] if is_special else encode_plain(text)
    return out

whole = encode_whole(''.join(t for t, _ in turn))
seg = encode_segmented(turn)
print('整串编码 长度', len(whole), '含 </think> id 吗', 9003 in whole)
print('分段编码 长度', len(seg), '含 </think> id 吗', 9003 in seg)
print('整串:', whole)
print('分段:', seg[:6], '...', seg[-6:])
print('区别只在正文那段：', encode_plain(body)[:8], '...')

def resolve_max_tokens(thinking, effort_max, context_left):
    base = 131072 if (thinking and effort_max) else 65536 if thinking else 8192
    return min(base, context_left)

for label, thinking, effort, left in [
    ('非思考，余 100000', False, False, 100000),
    ('思考，余 100000', True, False, 100000),
    ('思考+max，余 100000', True, True, 100000),
    ('思考+max，余 200000', True, True, 200000),
    ('非思考，余 3000', False, False, 3000),
]:
    print(f'{label:18s} -> {resolve_max_tokens(thinking, effort, left)}')
```

```output
整串编码 长度 26 含 </think> id 吗 True
分段编码 长度 33 含 </think> id 吗 False
整串: [9001, 532, 475, 483, 532, 467, 463, 533, 435, 438, 332, 9003, 332, 532, 491, 453, 528, 484, 470, 530, 460, 435, 531, 473, 490, 9002]
分段: [9001, 532, 475, 483, 532, 467] ... [460, 435, 531, 473, 490, 9002]
区别只在正文那段： [532, 475, 483, 532, 467, 463, 533, 435] ...
非思考，余 100000       -> 8192
思考，余 100000        -> 65536
思考+max，余 100000    -> 100000
思考+max，余 200000    -> 131072
非思考，余 3000         -> 3000
```

同一个用户正文「请解释 `</think>` 这个标签」：整串编码时 `</think>` 被认成控制 token（id 9003 出现），分段编码时它只是 7 个字节级 token。分段后整条序列长 26 改 33——那多出来的 7 个就是正文里的文字。没有任何报错，但模型看到的东西完全不同：整串时它的思考会被提前终止。

输出侧用同一机制：解析响应 token 流时，`</think>` 与 DSML 标签里的 `｜DSML｜` 特殊 token 都**按 token ID 认**，模型用普通 token 拼出同样的字符只会被当字面内容，不会获得结束思考或触发工具调用的能力。

## 分段编码的第二个好处：并行

Q&A 还给了另一层理由：特殊 token 的位置与边界在渲染时已经知道，而 BPE 的分词特性决定「特殊 token 之间」的普通文本段可以独立编码。于是编码器可以跳过「在普通文本里找特殊 token」这一步，**把各段并行编码再按原序拼接**。长上下文请求的分词时间因此下降——对齐换来的是可并行性，不只是安全性。

## V4 与 V4.1 的模板差异

{{fig:deepinfer-recipe-template|V4.1 与 V4 的三处模板差异（DSML 标签前导空格、推理档位数字 1–100、会话中 system 消息），以及 max_tokens 的默认三档。}}

checkpoint 里的 `encoding/README.md` 与 recipe 文档列了 V4.1 相对 V4 的三处差异：

| 项 | V4 | V4.1 |
| --- | --- | --- |
| DSML 标签名 | 无前导空格 | `calls / invoke / parameter` 前多一个空格 |
| 推理档位 | 自然语言描述 | 数字预算 1–100：`low=50`、`high=75`、`max=100`，默认 75，且只在思考模式开头出现 |
| 会话中 system 消息 | 不支持 | 用 `<｜System｜>` 特殊 token 承接，行为与 user 消息相同 |

三处都不改变「能用」这个事实，只改变输出质量——这正是它们危险的地方：改错了跑得下去，模型只是变笨一点。

**`max_tokens` 的默认值**由 `resolve_max_tokens` 定，同样按模式分档：非思考 8192、思考 65536、思考且档位为 max 时 131072，三档都会再被「上下文剩余长度」压低。prompt + `max_tokens` 超出上下文时返回错误，而不是截断。代码块里那五行就是把这条规则复算了一遍（余量 100000 时，思考+max 从 131072 压到 100000；余量 3000 时非思考压到 3000）。

## DeepInfer 侧的护栏：不兼容就直接抛错

`hugging_face/tokenizer.py` 的 `_apply_release_fixups` 是这页最值得抄的一段代码。它做的不是「修好」，而是**逐条断言、不符就 `ValueError`**：

| 断言 | 期望 | 违反时 |
| --- | --- | --- |
| BOS | `<｜begin▁of▁sentence｜>` 在 id 0 | `ValueError` |
| EOS | `<｜end▁of▁sentence｜>` 在 id 1 | `ValueError` |
| PAD | `<｜▁pad▁｜>` 在 id 2（或 EOS 别名） | `ValueError` |
| BOS/EOS 策略 | BOS 可配置、`add_eos_token=False` | `ValueError` |
| 21 个多模态占位 | `<|place_holder_mm_span_0000|>` 起，id 129280–129300 | `ValueError` |
| 自检 | `encode("", add_special_tokens=True) == [0]` 且 `pad_token_id == 2` | `ValueError` |

先检查「将要分配的 id」，再决定是否 `add_tokens`——注释解释得很清楚：插入顺序必须与运行期 `vocab_size + ImageTokenOffset` 的布局一致。检查通过后它才做三件修复：打开 `add_bos_token`、把 PAD 从 EOS 别名换成 `<｜▁pad▁｜>`、补注册缺失的多模态占位。`get_hf_tokenizer` 的 `tokenizer_compatibility` 默认 `"release"`（走这套策略），可切到 `"native"`（用你给的 tokenizer 配置，不做钉死）。

这层护栏覆盖不到渲染器——模板对不对、DSML 标签有没有前导空格，DeepInfer 一句都检查不了，全在 recipe 那边。

## 对齐怎么验证：三个检查点

{{fig:deepinfer-recipe-align|对齐的三个检查点：分词器断言、渲染器与权重版本绑定、缓存身份三元组；缺一个就会「能跑但慢慢变差」。}}

**① 分词器**：就是上一节那张表。注意它管的是「HF tokenizer 与运行期假设一致」，不是「HF tokenizer 与 recipe 一致」。

**② 渲染器**：模板版本必须与权重版本绑定（V4.1 的权重配 V4 的模板就会静默降质）；DSML 标签带前导空格；effort 数字只出现在思考模式开头；会话中 system 消息用 System 令牌续接。

**③ 缓存身份**：Q&A 说 KV 复用的判据是三元组 `(deployment configuration, model weights, user group)`——换权重、换块的字节布局、换分词器、或换任何会改变 KV 数值的框架版本，旧缓存都不能再用。「官方称没有在生产里做过缓存格式迁移」，这句话的推论是：**缓存不能跨版本救，只能作废重建**。

验证动作本身没有捷径，只能做对照实验：

1. 取同一段多轮对话（含 system、工具定义、一段带 `</think>` 拼写的用户正文），用 `encoding/encoding.py` 与 deepseek-recipe 各编一次，**逐 token 比对**。
2. 让模型在同一输入上各输出一轮，把两边解析回消息体，比对 `reasoning` / `content` / `tool_calls` 三个字段。
3. 换思考档位（low/high/max）与上下文余量边界各重复一次——`max_tokens` 的默认值与 `</think>` 的触发都在这些边界上露馅。

## 流式解析的边界

输出侧的实现细节也来自 Q&A，值得单独记一条：推理后端按 token 粒度返回 chunk，**单个 UTF-8 字符、一个 DSML 标签、一段工具参数都可能跨 chunk**。recipe 的处理是：

- 解到不完整的 UTF-8 字符时先缓冲相关 token，凑齐了再交给解析器；
- 状态机在 reasoning / body / tool-argument 三个阶段间维护状态，用**增量 KMP** 匹配分隔标记；chunk 结束在标记中间时保留匹配进度，下个 chunk 接着认，不回头重扫；
- 工具参数按 DSML 边界直接吐 JSON 片段：字符串值逐段转义，数组/对象这类非字符串值原样输出，不必先拼出完整参数对象再序列化。

这段逻辑不在 DeepInfer 仓库里（我搜过 DeepInfer 的 `deepinfer/` 目录，没有 `StreamProcessor` 或 DSML 相关代码），所以如果你打算自己写服务，这是必须自己实现的一层。

## 顺带一个数字：线上 KV 缓存的身份与寿命

Q&A 在讲 recipe 前后给了线上 cache 的运维口径，和第 ③ 个检查点配套看更有味道：线上 kvcache 存在 3FS 上，约 **100 PiB** SSD；TTL 按流量分两类——agent 流量 **3 天**、chatbot 流量 **7 天**；实测 TTL 降到 3 天会让 chatbot 命中率损失 **0.5%–1%**。匹配是 Entrypoint 对本地 kvcache-store 做**只读元数据的哈希链前缀匹配**，命中长度必须在路由前算出；取 KV 走异步进程从 3FS 搬到主机共享内存，再从共享内存 swap 进 HBM 是引擎进程里的线程，用 GDR（RDMA 网卡）绕开 CUDA copy engine 在小块拷贝上的差表现。

这一整套也不在开源仓库里——它属于上一页提到的「七个空虚函数」那一层。

## 本页未核实的部分

- **recipe 与 `encoding/encoding.py` 的逐 token 等价性**：本页只核对了文档描述与断言条件，**没有实跑两边编码做逐 token 比对**。
- **`resolve_max_tokens` 的边界条件**：8192 / 65536 / 131072 三档与「受剩余上下文限制」来自文档，具体取整方式（是否预留特殊 token 位）未核实。
- **deepseek-recipe 的版本与发布时间**：README 里只有功能描述，未核实其首次发布版本号。
- **`</think>` 与 `｜DSML｜` 的真实 token id**：Q&A 只说「按 token ID 认」，本页代码块里的 9003 / 9004 是玩具 id，不代表真实词表。
- **DSML 的完整语法**：只核实到标签名有前导空格与 `calls / invoke / parameter` 三个词，完整语法树未核实。
