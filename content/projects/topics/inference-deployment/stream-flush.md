---
title: 模型逐字输出，为什么页面在最后一秒才显示整段
summary: 记录每轮压缩之后接收端已经能解出的完整事件数，再把相同的生成器交给真实响应中间件。对照逐条、成组和收尾时才刷新的交付差异。
points:
  - 定位首批字节与首个可见事件之间的等待
  - 复现媒体类型如何改变流压缩路径
  - 量化刷新频率对输入积压和传输字节的影响
src: "[zlib 手册](https://zlib.net/manual.html) · [Starlette 0.50.0 的 GZipMiddleware](https://github.com/Kludex/starlette/blob/0.50.0/starlette/middleware/gzip.py) · [事件流规范](https://html.spec.whatwg.org/multipage/server-sent-events.html) · [NGINX 代理缓冲](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/stream-contract, inference-deployment/slow-reader, inference-deployment/disconnect-abort, inference-deployment/acceptance]
tags: [SSE, gzip, 代理缓冲, 首字延迟, 流式推理]
---

## 响应头很快，第一句话来得很晚

网关记录每次生成后都调过发送函数，客户端也很早就收到了字节。结果是屏幕长时间空白，最后几乎同时出现三段文字。即使生成速度读数稳定，这个问题也可能完全发生在模型之后。先问一个可以独立回答的问题。**每次发送完，接收端到底能解出几条完整的事件？**

以 gzip 为例，它可以先交付一个格式头，里面还没有足够的压缩数据让解码器还原正文。已经交付部分正文，也可能没有传到 SSE 事件结束所需的空行。即使事件已完整，它还可能只是角色、用量或心跳。验收第一段可见文本时，要一路查到业务字段。

## 拆开压缩和刷新

以下保持一个连续的 gzip 流，每次提供一条新事件。第一组只调用 compress，最后才结束压缩流。第二组每条之后再调用一次 Z_SYNC_FLUSH，让先前输入能在当前输出边界解开。Z_FINISH 才是最终收尾。两组的解码端都在每次新增字节到来时立刻工作。

{{fig:flush-visible|三个相同格式的事件送进压缩器。每列记录这一轮之后累计能读出的完整事件数。最后都还原为三条，最早可见的时刻却不同。}}

程序使用 Python 3.12.16，运行时 zlib 版本 1.2.12。这里特意把每条事件固定为单行 data 字段和两个 LF，以便直接数分隔符。对 CRLF、注释、多行字段和空事件应换用[完整解析流程]({{base}}/project/inference-deployment/stream-contract/)。

```python
import zlib

events = [f"data: {s}\n\n".encode() for s in "新内容"]

def emit(sync):
    c = zlib.compressobj(level=6, wbits=31)
    d = zlib.decompressobj(wbits=31)
    raw = b""
    ready = []
    for chunk in events:
        packet = c.compress(chunk)
        if sync:
            packet += c.flush(zlib.Z_SYNC_FLUSH)
        raw += d.decompress(packet)
        ready.append(raw.count(b"\n\n"))
    closed_before = d.eof
    raw += d.decompress(c.flush(zlib.Z_FINISH))
    assert raw == b"".join(events) and d.eof
    print(sync, ready, "收尾前结束", closed_before, "最终", raw.count(b"\n\n"))

emit(False)
emit(True)
```

```output
False [0, 0, 0] 收尾前结束 False 最终 3
True [1, 2, 3] 收尾前结束 False 最终 3
```

第一行前三个零表明，送完三条时连一条完整事件也读不出来。第二组每次都能多读一条。两组的 eof 在收尾前都是 False，证实尚未看到压缩流的最终结束标记。若客户端用「文件全部收齐」作为开始解码的条件，发送端每条都刷新也没有帮助。

这组结果只说明给定数据和压缩器的表现。对于更长、重复性不同的输入，压缩器可以在没有显式刷新时交出部分数据。反过来，强制刷新只能让压缩器交出已经积累的内容，不能要求代理、客户端或浏览器在同一时间把内容画到屏幕。

## 只改媒体类型，真实中间件怎样处理

把同一份正文交给 Starlette 0.50.0 的 StreamingResponse，外层套上 GZipMiddleware。请求声明支持 gzip，最小压缩大小设为 1。依次用事件流和普通文本两种媒体类型。下游记录响应的内容编码，并在每个 ASGI 正文消息到达时执行解码。

```bash
python - <<'PY'
import asyncio
import zlib
from starlette.responses import StreamingResponse
from starlette.middleware.gzip import GZipMiddleware

async def test(mime):
    async def chunks():
        for c in "新内容":
            yield f"data: {c}\n\n".encode()
    async def report(event):
        nonlocal plain, coding
        if event["type"] == "http.response.start":
            coding = dict(event["headers"]).get(b"content-encoding")
        else:
            data = event["body"]
            plain += decoder.decompress(data) if coding else data
            seen.append(plain.count(b"\n\n"))
    async def receive():
        raise RuntimeError("unexpected receive")

    plain, coding, seen = b"", None, []
    decoder = zlib.decompressobj(31)
    app = GZipMiddleware(StreamingResponse(chunks(), media_type=mime), minimum_size=1)
    scope = {"type":"http", "asgi":{"version":"3.0","spec_version":"2.4"},
             "headers":[(b"accept-encoding", b"gzip")]}
    await app(scope, receive, report)
    print(mime, coding, seen)
    assert plain.decode() == "".join(f"data: {c}\n\n" for c in "新内容")

for value in ["text/event-stream", "text/plain"]:
    asyncio.run(test(value))
PY
```

```output
text/event-stream None [1, 2, 3, 3]
text/plain b'gzip' [0, 0, 0, 3]
```

事件流分支没有内容编码，三次正文之后分别能看到一、二、三条。第四次是结束用的空正文，累计数仍为三。该版本的中间件对 `text/event-stream` 有专门的排除逻辑。普通文本分支则启用 gzip，当前输入下直到结束消息才能还原全部事件。

这也说明用文件大小门槛猜测整条链路会不会压缩并不充分。流式响应开始时完整长度往往未知。先查实际返回的 Content-Type 和 Content-Encoding，再确认是应用、中间件还是网关执行了压缩。给普通文本写上错误的类型来绕开压缩会让接收端误用解析方式。媒体类型应当描述协议本身。

## 每条都刷新，付出的成本有多大

把输入换成 40 条相似的短记录。每条都带递增序号，避免用完全相同的字符串。比较每 1、4、10 条同步刷新和全程不做同步刷新的结果。最后一组把步长定为 41，超过整批长度。每组另加一次正常的结束操作。

```python
import zlib

events = [f"data: {i} 返回答案\n\n".encode() for i in range(40)]

def measure(group):
    c = zlib.compressobj(level=6, wbits=31)
    d = zlib.decompressobj(wbits=31)
    sent = first = lag = 0
    text = b""
    for i,event in enumerate(events, start=1):
        chunk = c.compress(event)
        if i % group == 0:
            chunk += c.flush(zlib.Z_SYNC_FLUSH)
        sent += len(chunk)
        text += d.decompress(chunk)
        n = text.count(b"\n\n")
        if n and not first:
            first = i
        lag = max(lag, i - n)
    end = c.flush()
    text += d.decompress(end)
    assert d.eof and text == b"".join(events)
    print(group, first or "收尾", lag, sent+len(end))

for n in [1,4,10,41]:
    measure(n)
```

```output
1 1 0 452
4 4 3 246
10 10 9 200
41 收尾 40 150
```

四列依次为刷新步长、首次读到事件时已经提交的条数、每轮结束后最多积压的事件数，以及压缩流的最终字节数。逐条刷新把该观测点的积压降为零，输出有 452 字节。每四条刷新时，前三条会等待，输出降至 246 字节。只收尾的结果最小，只有 150 字节，却失去了这批输入的逐步可见性。

{{fig:flush-groups|同一批 40 条事件的本机结果。左边是一次发送结束后仍未还原的事件数峰值，右边是总字节。两轴单位不同，分开比较。}}

积压条数没有直接的毫秒含义。若稳定地每 50 毫秒产生一条，理想情况下每四条刷新会让一组的第一条多等 150 毫秒。若第一条之后模型停下来调用工具，等待就可能很长。对必须合并的小块，常见选择是同时限定最大等待时间和累计字节。定时刷新需要能在没有新词元时独立触发。

## 怎样找出真正缓冲的那一层

先固定一条仅按既定节奏产生编号事件的探针，绕开模型。按应用内接收、直连服务进程、经过代理、正式客户端四条路径对照。每条路径都记录第一条有效事件、相邻事件间隔与最终序号。尽量在各自的接收进程用单调时钟计算间隔，不把不同主机的未校准时间戳直接相减。

| 观察 | 应优先检查的证据 |
| --- | --- |
| 只有启用 gzip 后才成批出现 | 对比编码前后的增量和解压事件数 |
| 直连逐条可见，经过代理后成批 | 检查代理的响应缓冲与二次压缩，区分请求体缓冲 |
| 同一地址下脚本正常，页面最后才出现 | 比较增量读取、事件解析、界面状态提交和绘制时间 |
| 前半段正常，慢客户端后半段堆积 | 检查[发送积压]({{base}}/project/inference-deployment/slow-reader/)与每连接资源上限 |

对于使用 NGINX 的服务，核对生效位置的 `proxy_buffering` 以及是否允许上游用 X-Accel-Buffering 控制响应缓冲。先在隔离路由做一次只改变一个条件的对照。关闭缓冲会把下游的慢速更直接地传回上游，需同时测试高并发慢读者。

最后给探针加一段刻意停顿。第一条有效内容后暂停，时长大于产品允许的刷新等待上限。若客户端必须等到暂停结束才读到它，哪怕终态校验与吞吐全部通过，也应判这项流式交付验收失败。
