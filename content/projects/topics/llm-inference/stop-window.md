---
title: 终止串藏在词元中间，哪些字已经可以发给用户
summary: 用本地词表触发 Transformers 对跨词元终止串的判断，再实现只暂存待决后缀的流式交付。穷举两百种分块，核验终止标记和后面的文字不会被提前发出。
points:
  - 重现完整匹配与词元越过边界的差别
  - 将停止生成和裁剪可见文本分开
  - 验证正常收尾与待决前缀的处理
src: "[Transformers 4.57.3 的 StopStringCriteria](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/generation/stopping_criteria.py) · [生成循环与流式回调](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/generation/utils.py) · [Tokenizers 的 Fuse 解码器](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/fuse.rs)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/grammar-decoding, llm-inference/cache-fork, inference-deployment/stream-contract]
tags: [终止串, 分词器, 流式生成, 解码, 文本交付]
---

## 模型已经停了，界面却露出一个 E

设产品约定生成一段文字，遇到字符串 END 就停止，用户不应看到 END 及其后的内容。离线接口直接取第一个 END 之前的部分，测试都通过。打开流式推送，界面偶尔多出 E 或 EN。有时候终止标记整个出现，后面甚至紧跟着几个额外字符。

先把三层边界画清楚。生成器每次产出一个词元编号，解码器把若干编号还原成字符，网络层再把字符组织为事件。一个词元可能包含多个字符，终止串也可能跨越多个词元。即使后端在第一个能够判断停止的时刻就停止了计算，先前已经送到界面的字符也未必能撤回。

## 最后一枚词元跨过了终点

构造一个小词表，把 a、EN、D、Dxx 和 xENDx 都设成独立词元。用一个简单的连接式解码器，让词元的可见内容与拼接字符串一致。只考察一个终止串 END，大小写敏感，不做归一化。输入编号由程序直接构造，无需真实模型。

{{fig:stop-cross|每格是一个词元。第三行标记横跨两个词元，最后一个词元还多了 xx。第四行一枚词元包含整个标记以及它前后的额外字符。}}

下面运行 Python 3.12.16、tokenizers 0.22.2、Transformers 4.57.3 和 PyTorch 2.8.0。`StopStringCriteria` 在初始化时需要结合分词器检查词表。这个定制词表特意包含该版本内部清洗词表时使用的普通前缀 abcdef。运行阶段每次传入一条已经生成到当前位置的完整编号序列。

```bash
python - <<'PY'
import torch
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, StopStringCriteria

tokens = ["?", "abcdef", "a", "EN", "D", "END", "Dxx", "xENDx", "!"]
vocab = {s:i for i,s in enumerate(tokens)}
raw = Tokenizer(WordLevel(vocab=vocab, unk_token="?"))
raw.decoder = decoders.Fuse()
tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?")
stop = StopStringCriteria(tok, ["END"])
for pieces in [["a","EN"], ["a","EN","D"], ["a","EN","Dxx"],
               ["a","xENDx"], ["a","END","!"]]:
    ids = torch.tensor([[vocab[p] for p in pieces]])
    text = tok.decode(ids[0].tolist())
    print(pieces, text, text.endswith("END"), stop(ids, None).item())
PY
```

```output
['a', 'EN'] aEN False False
['a', 'EN', 'D'] aEND True True
['a', 'EN', 'Dxx'] aENDxx False True
['a', 'xENDx'] axENDx False True
['a', 'END', '!'] aEND! False False
```

每行后两个字段分别是简单的字符串末尾比较和真实停止条件的结果。第三行文本为 aENDxx，显然不以 END 结尾，但最近加入的 Dxx 完成了跨词元匹配，停止条件返回 True。第四行更直接，xENDx 单独就能覆盖整个终止串，前面的 x 属于应该保留的正常内容。

最后一行容易误解。aEND! 包含 END，但此次最新词元只有感叹号，匹配位置完全在旧历史里。该版本的判断关注最近词元是否参与匹配，所以返回 False。若调用方跳过若干步才检查一次，就可能错过真正应该停下来的时刻。对一次接收多个新词元的接口，需要覆盖整个新增区间。

## 两道判断应分别实现

停止条件关心是否继续让模型生成下一步。用户侧裁剪关心这一轮新增字符中的哪一部分可以交付。在 Transformers 4.57.3 的常规生成循环里，新词元被追加到序列并可交给流式回调，停止条件并不替应用自动删掉已产生的终止文本。

如果 a 与 xENDx 一起解成 axENDx，正确可见部分是 ax。把最后一个词元整体删掉会少一个 x，保留整枚词元则多出 ENDx。同样，若上一轮已经把 EN 原样发布，下一轮才知道它和 D 组成终止串，即使删掉新词元也已经太晚。

## 只留下仍可能改变含义的后缀

假设输入增量已经是稳定的字符流，不会因为后来的解码操作而改写先前字符。每次收到一段，把上次暂存的后缀放在前面。先在这段合并文本里找完整 END。若找到，发布它之前的部分并结束。若没有找到，取同时满足两个条件的最长后缀。

1. 它恰好出现在当前文本最末尾。
2. 它是终止串的一个真前缀，也就是比完整标记更短的开头。

对 END 而言，可能留下空串、E 或 EN。其他更早的字符已不可能和未来输入一起形成终止串，可以立即交付。正常流结束时，如果暂存区只剩不完整的 E 或 EN，应把它们作为普通文字补发。

{{fig:stop-hold|收到「答案E」时立即交付「答案」，暂存 E。接到 N 时暂存变成 EN。最后一个增量若以 D 开始就终止，若改成 X 则把 EX 一起交付。}}

以下用标准库实现一个可直接运行的单标记版本。输出中保留空字符串，便于观察当前这次输入没有任何新增可交付字符。随后对三份短文本的全部相邻切法逐一回放，参考值来自对完整字符串做一次 `partition`。

```python
def deliver(parts, marker):
    if not marker:
        raise ValueError("空终止串")
    held = ""
    for part in parts:
        text = held + part
        hit = text.find(marker)
        if hit >= 0:
            yield text[:hit]
            return
        size = min(len(text), len(marker)-1)
        while size and not text.endswith(marker[:size]):
            size -= 1
        cut = len(text) - size
        yield text[:cut]
        held = text[cut:]
    yield held

for parts in [["答案E", "N", "D余"], ["答案E", "X"], ["答案EN"]]:
    chunks = list(deliver(parts, "END"))
    print(parts, chunks, "".join(chunks))

total = 0
for text, stop in [("甲END乙END", "END"), ("乙aabab丙", "abab"), ("尾部EN", "END")]:
    for mask in range(1 << (len(text)-1)):
        cuts = [0]+[i+1 for i in range(len(text)-1) if mask & (1<<i)]+[len(text)]
        parts = [text[a:b] for a,b in zip(cuts,cuts[1:])]
        assert "".join(deliver(parts, stop)) == text.partition(stop)[0]
        total += 1
print(total, "种分块一致")
```

```output
['答案E', 'N', 'D余'] ['答案', '', ''] 答案
['答案E', 'X'] ['答案', 'EX', ''] 答案EX
['答案EN'] ['答案', 'EN'] 答案EN
200 种分块一致
```

第一条八字符文本有七个可切位置，共 128 种切分。第二条使用存在自重叠的终止串 abab，共 64 种。第三条只有不完整尾部，共 8 种，一起验证了 200 种输入方式。第二条特别适合发现「失配就把整个暂存区清空」的错误。前一段虽然没有完成匹配，它的末尾仍可能是下一次匹配的起点。

## 暂存区需要多大，延迟由什么决定

对长度 m 的单个标记，每次处理后最多留下 m−1 个字符。当标记很长或存在大量重复前缀时，示例中的逐个缩短比较可能反复扫描相同字符串。高吞吐服务可以构建前缀失败转移表，让匹配状态跨事件保存，再用同一组切分测试核对可见结果。

字符上限不等于等待时间上限。若恰好输出 E 后模型长时间没有新结果，E 只能保持待定。若产品允许提前展示暂定文字，需要支持明确的修订协议。对只能追加的文本流，发现中断后不能把它自动当成一次正常完成。是否补发未确定的后缀，要由重连和错误交付的规则共同决定。

## 接进真实服务前再测三项

首先确定标记是否允许跨越提示词与新回答的边界。若只允许在回答内部匹配，就不能把提示词最后一个 E 当成回答已经收到的字符。其次确认分词器的增量解码是否有稳定前缀，尤其是字节级词元、多字节字符和会合并空白的解码器。网络层的字节分块另用[流式交付实验]({{base}}/project/inference-deployment/stream-contract/)核对。

最后明确多标记的优先级。若同时允许 EN 和 END，收到 EN 时立刻停止与继续等待更长匹配，定义出来的是两套不同的服务行为。本页程序只处理单一标记。扩展时先固定策略，再增加标记互为前缀、同一事件有多处完整匹配和取消后继续生成的测试。每次分别比较模型停止位置、最终可见文本和已经推送的增量，避免只核验其中一层。
