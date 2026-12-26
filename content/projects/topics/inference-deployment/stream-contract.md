---
title: 流式回答为什么少了最后一个字？逐字节验证 SSE
summary: 网络分片可能切开中文字符、换行符和 JSON。用一个可单字节喂入的解析器，把传输完整、事件完整和业务完成分别验收。
points:
  - 增量解码与事件边界
  - 任意切分下保持结果一致
  - 断线、截断和首字测量
src: "[WHATWG 事件流解析规则](https://html.spec.whatwg.org/multipage/server-sent-events.html) · [Python 增量解码器](https://docs.python.org/3/library/codecs.html)"
verified: 2026-12-26
updated: 2026-12-26
math: false
ran: Python 3.12.16
see_also: [llm-inference/lifecycle, llm-inference/grammar-decoding, inference-deployment/acceptance, inference-deployment/graceful-drain]
tags: [SSE, UTF-8, 流式响应, 协议验收]
---

## 同一段字节，两台客户端看见不同结果

服务端记录了完整回答，网页偶尔在中文里出现替换字符，命令行客户端却一直正常。换成更长的输出又出现另一个症状，最后一个 JSON 对象有时只剩半截。问题可以先缩小到一条无需运行模型的测试。**让完全相同的字节以不同边界送进同一个解析器，最终事件列表是否保持一致？**

模型可能一轮发出零个、一个或多个可见字符。服务端可以合并多个增量再写出。代理、压缩层和客户端读取缓冲又可能重新切分字节。一次网络读取恰好得到一个 JSON 对象，是一次巧合。读取次数也不能当作生成 token 数。

下面以 Server-Sent Events 的数据字段为例。假设业务在每个完整事件的 `data` 中放一个 JSON 对象，最后用特殊数据串 `[DONE]` 确认正常结束。这是我们为测试选的接口约定。SSE 规范不要求所有应用都使用这个终止串，其他服务可能把结束原因放在专门事件或 JSON 字段里。

## 沿着三个边界逐层拆开

第一层处理字节。SSE 事件流使用 UTF-8。汉字「书」编码成十六进制 E4 B9 A6。如果某次读取以 E4 B9 结束，单独对它调用普通解码可能报错。忽略错误就丢字，替换错误则产生乱码。增量解码器会记下不完整的尾部，下一批字节到达时再一起处理。

第二层识别行和事件。换行可以是 CRLF、单独的 LF 或 CR。上一块最后一个字符是 CR，下一块第一个字符是 LF 时，它们合起来只算一次换行。冒号开头的是注释。字段按第一个冒号切分，只去掉值开头至多一个普通空格。多个 `data` 字段以换行拼接，遇到空行才分派事件。

第三层才解释业务内容。先判断是否为约定的终止事件，再尝试把完整数据解析为 JSON，校验字段类型和序号。一个事件可能只有角色、用量或工具调用的片段。前两层都正确，也不保证已经得到用户可见的文本。

{{fig:stream-layers|先拼 UTF-8 字节，再识别 SSE 空行，最后检查业务对象。任何一层提前把一次读取当作完整消息，都会把后续层带偏。}}

## 一个能接收任意小分片的测试器

这个例子聚焦 `data`，跳过注释和其他字段，不处理浏览器自动重连、事件类型和最后事件编号。为了让异常在验收时暴露，解码使用严格错误策略。正式服务还应限制单行和单事件长度，避免对迟迟没有换行的输入无限缓存。

```python
import codecs
import json

def events(parts):
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    line, fields = [], []
    previous_cr = False
    for chunk in parts:
        for c in decoder.decode(chunk):
            if c == "\n" and previous_cr:
                previous_cr = False
                continue
            previous_cr = c == "\r"
            if c not in "\r\n":
                line.append(c)
                continue
            s = "".join(line)
            line.clear()
            if not s:
                if fields:
                    yield "\n".join(fields)
                    fields.clear()
            elif not s.startswith(":"):
                name, _, value = s.partition(":")
                if name == "data":
                    fields.append(value.removeprefix(" "))
    decoder.decode(b"", final=True)

wire = (': ping\r\ndata: {"text":\r\ndata: "书"}\r\n\r\n'
        'data: [DONE]\n\n').encode()
expected = ['{"text":\n"书"}', "[DONE]"]
for cut in range(len(wire) + 1):
    assert list(events([wire[:cut], wire[cut:]])) == expected
parts = [wire[i:i+1] for i in range(len(wire))]
data = list(events(parts))
print("所有双段切分通过", len(wire) + 1)
print(json.loads(data[0])["text"], data[1])
print("少最后一个换行", list(events([wire[:-1]])))
try:
    list(events(["书".encode()[:2]]))
except UnicodeDecodeError:
    print("UTF-8 字符未结束")
```
```output
所有双段切分通过 55
书 [DONE]
少最后一个换行 ['{"text":\n"书"}']
UTF-8 字符未结束
```

最后的 `final=True` 是告诉解码器，后面再也没有字节了。若有半个中文字符尚未拼完，在这里发现。事件流本身也有结束规则。按照 WHATWG 的解析算法，流结束时尚未由空行触发的待发数据要丢弃。给残缺的流人工补上两个换行，可能把一个未交付的结束事件错误地算成成功。

两行 `data` 在冒号后的位置插入一个换行，示例的 JSON 仍然合法，因为该位置允许空白。若服务端把一个 JSON 字符串字面量从中间拆成两条数据行，拼接时多出来的原始换行可能违反 JSON 语法。网络分片不会产生这个换行，只有应用实际写出的字段边界才会。

## 诊断时，先找第一个不同的阶段

把录制的无敏感信息测试流依次送到直连客户端、代理后的客户端和页面渲染层。比较每一层已确认的完整事件数量、事件序号和累积内容长度。若代理压缩了响应，比较前先把两边统一到解压后的字节层。只看传输层字节数，压缩比例和分块编码都会干扰判断。

{{fig:stream-failure|同样是连接关闭，可能发生在字符中、事件中，也可能发生在已收到业务结束标记之后。三种情况应分别记录。}}

| 观察 | 优先排查 | 要保留的证据 |
| --- | --- | --- |
| 同一串字节换种切分就变乱码 | 分片解码 | 首个不同字符附近的测试字节 |
| 字符一致，事件数量不同 | CRLF 与空行 | 字段行序和行终止方式 |
| 事件完整，页面少字 | 增量合并与渲染 | 每次追加前后的内容长度 |
| 内容看似完整，缺结束事件 | 截断与上游取消 | 结束原因、连接关闭时刻 |

不要只记录 HTTP 状态码。服务开始写出响应头之后，上游仍可能失败。客户端收到了成功状态和一半答案，仪表盘却把它计入成功，尾部损失就会永远藏在统计里。将正常终止、协议错误、传输中断和用户主动取消分开，保留这一批中每类请求的数量。

## 首字慢，可能是代理在攒数据

给请求加上同一条追踪标识，记录客户端发出请求、收到响应头、收到首个完整事件、收到首段非空内容、完成首次绘制五个时刻。服务端另记首个生成结果和第一次写出。跨机时钟没有校准时，只比较各自主机内部的时间差，再用请求标识配对。不要直接把两个墙钟时间相减当网络耗时。

如果直连时每隔几十毫秒能读到一段，经过代理后却成秒地成批出现，先用固定节奏的合成事件源测试代理缓冲与刷新策略。若两条通路的完整事件到达都及时，页面仍卡住，就检查主线程是否在每个增量上重复解析整个 Markdown 文档。把生成速度与展示速度分开后，才知道改哪个组件。

上线前再断开一条已经输出内容的连接。没有明确的事件去重编号和可恢复的服务端状态时，重新请求可能得到另一段回答，简单拼接会造成重复甚至语义冲突。让界面保留已确认片段，清楚标记这次回答中断。对会触发外部动作的任务，只有拿到独立的执行结果和幂等标识，才可决定是否再次提交。

再把上面的测试器放进客户端回归集，加入只有注释、空数据字段、连续空行和多个事件粘在一块的输入。每次替换网络库都跑同一组用例，能够把协议回归与模型版本变化分开。

尤其要保留单字节切分这条用例，它能在很短的输入里同时覆盖多字节字符边界与 CRLF 边界。
