---
title: 同一前缀继续两条回答，缓存应该从哪里分开
summary: 离线创建两层 Llama，用一份动态缓存依次生成两条分支。比较共用、复制和回退的分数，再检查生成末尾没有进入缓存的词元与滑动层的回退限制。
points:
  - 验证共享可变状态造成的分支串接
  - 对齐已提交词元和实际缓存长度
  - 区分缩短可见前缀与释放存储
src: "[Transformers 4.57.3 缓存实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py) · [生成循环与返回缓存](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/generation/utils.py) · [Llama 前向与缓存位置](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/causal-corner, llm-inference/beam-parents, llm-inference/hybrid-kv, llm-inference/spec-basics]
tags: [前缀复用, 动态缓存, 分支, 生成, 回退]
---

## 第二个候选悄悄接在第一个后面

一个评测器先读取共同提示 [5, 6, 7]，然后分别比较两个候选。A 的续文是 [20, 21]，B 只有 [30]。希望复用提示的键值缓存，避免把前三个词元重复处理。程序把缓存对象传给 A，再把同一个对象传给 B。服务没有报错，B 的结果却和单独运行不同。

先确认缓存接口返回的是不可变快照，还是一个会被前向计算继续更新的对象。若它在原地维护自己的各层状态，A 处理结束后，最初引用的对象可能已经表示 [5, 6, 7, 20, 21]。B 在这个对象上继续，就读到了不属于它的两个历史位置。

{{fig:fork-alias|上排两个变量指向同一个动态对象，处理 B 时已经包含 A 的续文。下排各自维护可写尾部，只复用共同的三个词元。}}

## 三条路径，拿独立重算当裁判

下例在 Python 3.12.16、PyTorch 2.8.0 和 Transformers 4.57.3 下使用 CPU。直接创建随机初始化的两层 Llama，四个查询头与两组键值头，明确选用 eager 注意力，不下载权重。测试比较的是固定输入下的四十个下一词元分数，不涉及语言质量。

先对完整的 [5, 6, 7, 30] 一次前向，保留最后一行作为独立参考。三组试验都从同一份提示缓存的副本开始。共用组把 A 和 B 交给同一个可变对象。独立组给 A 另一份副本。回退组等 A 完成后，将缓存缩回提示的三个位置，再处理 B。

```bash
python - <<'PY'
from copy import deepcopy
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  attn_implementation="eager", pad_token_id=0, eos_token_id=None)
torch.manual_seed(71)
m = LlamaForCausalLM(cfg).double().eval()
base = torch.tensor([[5,6,7]])
a, b = torch.tensor([[20,21]]), torch.tensor([[30]])
with torch.inference_mode():
    seed = m(base, use_cache=True, past_key_values=DynamicCache(config=cfg)).past_key_values
    reference = m(torch.cat([base,b],dim=1), use_cache=False).logits[:, -1]
    for mode in ("共用", "独立", "回退"):
        state = deepcopy(seed)
        branch = deepcopy(state) if mode == "独立" else state
        m(a, past_key_values=branch, use_cache=True)
        before = state.get_seq_length()
        if mode == "回退":
            state.crop(base.size(1))
        y = m(b,past_key_values=state,use_cache=True).logits[:, -1]
        same = torch.allclose(y,reference,atol=1e-8,rtol=0)
        print(mode, before, state.get_seq_length(), same)
        assert same == (mode != "共用")
    out = m.generate(base, max_new_tokens=3, do_sample=False, use_cache=True,
                     return_dict_in_generate=True, attention_mask=torch.ones_like(base))
    ready = out.past_key_values.get_seq_length()
    tail = out.sequences[:, ready:]
    print("序列、已缓存、待处理", out.sequences.size(1), ready, tail.size(1))
    next_score = m(tail, past_key_values=out.past_key_values, use_cache=True).logits[:, -1]
    direct = m(out.sequences, use_cache=False).logits[:, -1]
    torch.testing.assert_close(next_score, direct, atol=1e-8, rtol=0)
PY
```

```output
共用 5 6 False
独立 3 4 True
回退 5 4 True
序列、已缓存、待处理 6 5 1
```

前三行依次是策略、A 结束后留给 B 的缓存长度、B 结束后的长度，以及是否匹配完整参考。共用路径把 B 写到了第六个位置，参考结果自然不再成立。独立组从长度 3 开始，回退组在 A 完成时长度为 5，回退后再处理 B，最终都在长度 4 处复现了参考。

这段程序只在小规模测试里使用深拷贝。若有一百个候选，复制一百份完整长提示很可能抵消前缀复用的收益。分页系统可以让多个分支指向共同的只读前缀，在扩展时为每个分支准备自己的可写空间。若最后一页只填了部分位置，分支在同一页内继续追加时尤其要检查写入隔离。回退方案则以串行处理为前提，同时运行的分支不能在彼此使用缓存时随意裁剪。

## 生成结束时，最后一个词元可能还没进入缓存

程序的最后一行来自同一模型的贪心生成。让它无提前结束地追加三个词元，返回的完整序列长度是 6，动态缓存实际覆盖 5 个位置，仍有一个词元需要前向处理。

从生成循环看，每轮先把还没有处理的输入送进模型，同时更新这些输入位置的键值状态，再从最后一行分数中选取下一词元。选中的编号立即追加到返回序列中。若这时正好达到长度上限，就不会再有一轮前向来处理刚刚选出的词元。因而**已经交给调用方的序列长度与已经进入模型的历史长度可以不同**。

{{fig:fork-last|前三个位置来自提示。第一次前向选出第 4 个词元，第二次处理它并选出第 5 个，第三次处理第 5 个并选出第 6 个。到达上限时，最后一个位置仍然待处理。}}

在这个固定的单序列动态缓存例子里，程序读取真实覆盖长度，只把缺少的尾部再喂进去，所得下一步分数与一次输入六个词元的参考一致。换成多序列、提前结束、填充、滑动缓存或其他生成后端，不能把「总是少一个」写成协议。需要同时确认缓存对应的逻辑前缀、各条序列的有效位置与返回编号。

## 投机验证后，用长度相等作判断会怎样

考虑一个独立的验证过程。已确认前缀 [5, 6, 7]，模型在验证时还写入了三个候选 [20, 21, 22] 的状态。若前两个候选被接受，第三个被替换为 30，新的确认序列仍然有六个位置。先前的缓存也恰好有六个位置，却在最后一项上不同。

以下程序枚举接受零、一、两个候选的情形。对每种情况，只保留真正与确认历史相同的部分，剩下的修正词元等待重新处理。最后一列验证直接按目标长度切片是否正确。

```python
def split(prefix, proposed, accepted, correction):
    assert 0 <= accepted < len(proposed)
    seen = prefix + proposed
    keep = len(prefix) + accepted
    committed = prefix + proposed[:accepted] + [correction]
    return seen, keep, committed, committed[keep:]

for k in range(3):
    cache, limit, ids, pending = split([5,6,7], [20,21,22], k, 30)
    assert cache[:limit] + pending == ids
    print(k, cache[:limit], ids, pending, cache[:len(ids)] == ids)
```

```output
0 [5, 6, 7] [5, 6, 7, 30] [30] False
1 [5, 6, 7, 20] [5, 6, 7, 20, 30] [30] False
2 [5, 6, 7, 20, 21] [5, 6, 7, 20, 21, 30] [30] False
```

这些例子只模拟第一个拒绝位置之后用一个新编号修正的协议。若全部候选被接受，或引擎会立即把修正词元也做一次前向，待处理区间会不同。验收应固定一份可追踪的词元历史，在产生分歧的那一步比较完整重算和恢复后的下一行分数。

## 能缩短状态，不一定能交还内存

继续在相同版本上直接测试两类缓存层。每个位置只有一个 32 位浮点数，内容直接设成它的逻辑位置。先写入五个位置，再尝试回退到长度 3。输出依次为累计逻辑长度、当前能看到的键、可见元素占用的字节和底层存储字节。

```bash
python - <<'PY'
import torch
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

def describe(layer):
    k = layer.keys
    print(layer.get_seq_length(), k.flatten().tolist(),
          k.numel()*k.element_size(), k.untyped_storage().nbytes())

x = torch.arange(5, dtype=torch.float32).reshape(1,1,5,1)
for layer in (DynamicLayer(), DynamicSlidingWindowLayer(sliding_window=4)):
    layer.update(x, x)
    describe(layer)
    try:
        layer.crop(3)
    except ValueError as exc:
        print(type(exc).__name__)
    else:
        describe(layer)
PY
```

```output
5 [0.0, 1.0, 2.0, 3.0, 4.0] 20 20
3 [0.0, 1.0, 2.0] 12 20
5 [2.0, 3.0, 4.0] 12 20
ValueError
```

普通动态层缩短后可见数据从 20 字节变为 12 字节，底层存储仍为 20 字节。查看该版本实现，这一步用的是前缀切片。若大量分支回退之后显存没有立刻减少，先检查视图是否仍然持有原存储。

窗口为 4 的动态滑动层在写入五个位置后，计数仍为 5，留给下一轮的历史只有 [2, 3, 4]。要恢复长度 3 时需要更早的位置，该版本的接口在窗口已经填满后直接拒绝这类回退。即使底层存储看起来仍占 20 字节，也不能绕过层的状态约定擅自把它当作可恢复历史。

## 在真实引擎里验证分支互不干扰

固定提示，对 A、B 分别完整重算。然后按 A 后 B、B 后 A、取消 A 再继续 B 三种顺序运行，逐次比较各自的首个续写分数和缓存有效位置。把分叉点安排在页末、页中、刚进入滑动窗口与已超出窗口四处。一次通过不足以证明所有层都有相同的回退能力。

若只有分支顺序影响结果，先查共享可写状态。若只在生成结束后继续时失败，核对最后待处理编号。若只在长提示里失败，逐层检查历史保留范围。最后再分别记录重算耗时、临时拷贝峰值、分支取消后的存活引用以及真正能回收的存储。
