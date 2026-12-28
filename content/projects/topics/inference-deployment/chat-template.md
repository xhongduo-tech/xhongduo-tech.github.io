---
title: 同一段对话搬到服务端，为什么多了一枚起始词元
summary: 构造一个离线可跑的分词器，让对话模板和后处理器分别插入起始标记。再比较发起回答、结束历史和续写已有回答的三种尾部，建立逐编号的迁移验收。
points:
  - 用真实分词器复现重复起始标记
  - 识别隐藏控制词元造成的输入分歧
  - 用固定查询算出一枚额外词元对注意力的影响
src: "[Transformers 4.57.3 的对话模板](https://huggingface.co/docs/transformers/v4.57.3/en/chat_templating) · [模板调用和分词](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/tokenization_utils_base.py) · [续写末条消息的实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/utils/chat_template_utils.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/model-prep, inference-deployment/weight-match, llm-inference/stop-window, llm-inference/media-cache]
tags: [对话模板, 分词器, 词元编号, 生成提示, 服务迁移]
---

## 先比进入模型的那一行数字

离线测试时，脚本把角色消息直接交给分词器，得到一串输入编号。上线后，网关为了支持不同推理引擎，先把消息渲染成字符串，再把字符串交给后端。两边日志里都只有用户问的「颜色」二字，权重版本也相同。为什么后端统计的输入长度多了一位？

可以暂时不启动模型。把两条路径拆成四个可见对象，分别保存结构化消息、模板渲染结果、分词器后处理之后的编号，以及送进模型时真正有效的位置。只保留去掉特殊标记后的文本，会抹掉恰好需要比较的部分。

## 起始标记被两个组件各加了一次

构造一个只有七个词元的教学词表。编号 0 是未知符号，1 是序列起始，2 是消息结束，3 是用户角色，4 是助手角色，5 代表「颜色」，6 代表「蓝」。模板在开头放一枚起始标记。分词器的通用后处理器也会在开启特殊词元处理时加一枚。

{{fig:chat-bos|上行由模板直接产生编号。下行先渲染成字符串，再让通用分词路径加上起始标记。去除特殊词元后，两串编号都只显示「颜色」。}}

使用 Python 3.12.16、tokenizers 0.22.2 和 Transformers 4.57.3。在本地定义词表、模板与后处理器，不需要模型仓库。例子里的角色写法和标记仅用于实验。实际模型要以训练时使用的模板、特殊编号和分词器配置为准。

```bash
python - <<'PY'
from tokenizers import Tokenizer, pre_tokenizers, processors
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

words = ["?", "<bos>", "<end>", "<user>", "<assistant>", "颜色", "蓝"]
raw = Tokenizer(WordLevel({s:i for i,s in enumerate(words)}, unk_token="?"))
raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
raw.post_processor = processors.TemplateProcessing(
    single="<bos> $A", special_tokens=[("<bos>", 1)])
tpl = ("{{ bos_token }}{% for m in messages %}"
       "<{{ m.role }}>{{ m.content }}{{ eos_token }}{% endfor %}"
       "{% if add_generation_prompt %}<assistant>{% endif %}")
tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?",
    bos_token="<bos>", eos_token="<end>", chat_template=tpl,
    additional_special_tokens=["<assistant>", "<user>"])

chat = [{"role":"user", "content":"颜色"}]
def render(messages=chat, **kw):
    return tok.apply_chat_template(messages, **kw)

s = render(tokenize=False, add_generation_prompt=True)
ids = render(add_generation_prompt=True)
dup = tok(s).input_ids
print(s)
print(ids, dup)
assert tok(s, add_special_tokens=False).input_ids == ids
assert dup == [1] + ids
print([tok.decode(x, skip_special_tokens=True) for x in [ids,dup]])

partial = chat + [{"role":"assistant","content":"蓝"}]
print(render(partial))
print(render(partial, continue_final_message=True))
print(render(partial, add_generation_prompt=True))
try:
    render(partial, continue_final_message=True, add_generation_prompt=True)
except ValueError as e:
    print(type(e).__name__)
PY
```

```output
<bos><user>颜色<end><assistant>
[1, 3, 5, 2, 4] [1, 1, 3, 5, 2, 4]
['颜色', '颜色']
[1, 3, 5, 2, 4, 6, 2]
[1, 3, 5, 2, 4, 6]
[1, 3, 5, 2, 4, 6, 2, 4]
ValueError
```

直接请求编号得到 `[1, 3, 5, 2, 4]`。把渲染后的字符串再次按默认方式分词，变成 `[1, 1, 3, 5, 2, 4]`。在这个版本中，模板直接分词时会避免再添加一遍通用特殊标记。若必须经过字符串接口，明确传入 `add_special_tokens=False` 能在此例恢复一致。

第三行两份解码结果相同。把这项比较当成迁移验收，重复的 1 就会完全消失。反过来，如果另一种输入接口提供的是未经格式化的普通文本，且模型要求单独补上开头标记，直接套用关闭后处理的修复又会造成缺失。先明确每个特殊标记由谁生成。

## 同一个助手前缀，是已结束的回答还是待续写的内容

在用户消息后追加一条角色为 assistant、内容为「蓝」的消息。实验中另外三串编号有相同的前六位，差异发生在最后一个内容词元之后。

| 调用目的 | 最后的编号 | 对这个模板的含义 |
| --- | --- | --- |
| 记录已经完成的回答 | 4、6、2 | 助手说完「蓝」，消息结束 |
| 继续最后一条消息 | 4、6 | 末尾仍是「蓝」，生成从这里接下去 |
| 新开一条助手消息 | 4、6、2、4 | 先结束前一条，再放入新的角色开头 |

`continue_final_message` 与 `add_generation_prompt` 同时打开会得到 ValueError。实际使用中，想给一段结构化输出预填开头时，常常需要第二种模式。把它换成第三种，模型看到的上下文已经有一个完成的回答。某些模型没有专用助手起始词元，模板对生成提示参数也可能没有可见反应，应按模型分别记录参考序列。

## 多一枚控制词元会带来多大偏差

把另一个问题独立出来。固定一枚查询，假定五个键经过指数变换后的未归一化权重依次为 2、1、3、1、1，对应的标量值为 −2、0、2、0、0。注意力输出是加权和除以总权重。先让重复的起始键与原键拥有完全相同的权重和值，这样能单独观察重复计数的作用。

{{fig:chat-mass|重复起始键时，原本贡献负值的那项多算了一次。即使其他键与查询完全固定，分子由 2 变为 −2，分母从 8 变为 10。}}

以下只用 Python 标准库。先给出与参考输入完全一致的前缀长度，再打印第一个分歧位置各自的编号。末尾使用切片，使一方提前结束时也能显示空列表。

```python
from fractions import Fraction

base = [1,3,5,2,4]
weights = {1:2, 2:1, 3:1, 4:1, 5:3}
values = {1:-2, 2:0, 3:0, 4:0, 5:2}

def audit(reference, got):
    i = 0
    while i < min(len(reference),len(got)) and reference[i] == got[i]:
        i += 1
    print("一致前缀", i, "差异处", reference[i:i+1], got[i:i+1])
    total = sum(weights[k] for k in got)
    numerator = sum(weights[k]*values[k] for k in got)
    print("总权重", total, "输出", Fraction(numerator, total))

for x in [base, [1] + base, base[1:], [1] + base[:-1]]:
    audit(base, x)
```

```output
一致前缀 5 差异处 [] []
总权重 8 输出 1/4
一致前缀 1 差异处 [3] [1]
总权重 10 输出 -1/5
一致前缀 0 差异处 [1] [3]
总权重 6 输出 1
一致前缀 1 差异处 [3] [1]
总权重 9 输出 -2/9
```

参考值为 1/4，重复一次起始键后变成 −1/5，删去起始键则变成 1。最后一组额外加入起始键又移掉助手开头，总长度仍是五，输出为 −2/9。只核对输入总长也会漏掉最后一组。

本例固定查询，只比较它所能看到的历史集合。真实模型若末尾角色发生改变，查询本身也会改变。位置、因果掩码和深层表示还会继续影响结果。这里的符号翻转是构造算例，不代表某个实际语言模型会回答成另一种颜色。

## 发布前做一次带反例的对照

选取单轮问答、完整多轮、续写前缀和包含工具结果的输入。把同一份脱敏消息分别交给训练参考路径、线上请求入口与后端实际预处理。逐项比对有效位置上的编号和控制标记边界，保留首次差异附近的短窗口。若服务分词器会左填充，先用掩码找出有效位置，再独立比较有效位置对应的位置编号。多模态接口还要核查图像占位被替换成的[视觉输入]({{base}}/project/llm-inference/media-cache/)。

在相同模型和模板的无损迁移里，有效编号必须逐项一致。保留一条故意重复起始标记的负例，确认测试会指出第二个位置的 3 与 1。若差异从位置零就出现，先查分词器和后处理器。若只差末尾，查续写、助手开头和截断方向。若编号完全对齐但首步仍有明显差异，才继续检查权重加载、数值精度和后端计算。

最后别把填充、结束和停止串混为一件事。有的接口会在模型之外根据停止串裁剪输出。输入控制符正确也不能保证前端交付完整，仍需单独验证[增量终止边界]({{base}}/project/llm-inference/stop-window/)。
