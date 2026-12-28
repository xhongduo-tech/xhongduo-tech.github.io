---
title: 浏览器断开以后，谁来停掉仍在生成的请求
summary: 在进程内分别让接收端报告断线和发送端抛出异常，观察同一响应迭代器的清理时机。再把断点提前到第一枚词元之前，找出永远走不到的释放逻辑。
points:
  - 区分接收断线和发送失败的通知路径
  - 检查异步生成器尚未进入与暂停在产出处两种状态
  - 建立从停止交付到引擎确认释放的验收条件
src: "[ASGI HTTP 规范](https://asgi.readthedocs.io/en/stable/specs/www.html) · [Starlette 0.50.0 的 StreamingResponse](https://github.com/Kludex/starlette/blob/0.50.0/starlette/responses.py) · [Python 3.12 的 aclosing](https://docs.python.org/3.12/library/contextlib.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/slow-reader, inference-deployment/cancel-thread, inference-deployment/graceful-drain, inference-deployment/voice-barge]
tags: [流式响应, 断线, 请求取消, 资源回收, ASGI]
---

## 用户关掉了标签页，为什么下一条请求还在等

假设网关收到请求 A，先向引擎申请一个生成槽，再把结果做成异步迭代器，边生成边返回。客户端关掉页面，HTTP 日志很快结束，设备上的 A 仍在解码。另一个请求 B 已拿到网关退还的名额，却没有足够的缓存页可以运行。

沿 A 的唯一尝试编号查三份记录。客户端已经放弃接收了吗？网关是否向引擎递交了取消？负责调度的进程是否确认这次尝试已经结束？即使请求途中没有重试，三个时刻也可以相差很远。先在单进程做一个更小的实验，看看光是前一层的清理就有哪些分支。

## 两种断开通知落在不同位置

ASGI 是异步 Python 服务与应用之间的一套接口。应用可以调用 receive 接收事件，也可以调用 send 发出响应。连接断开后，应用可能从 receive 得到 `http.disconnect`。HTTP 子规范 2.4 增加了发送到已关闭连接时应抛出 OSError 子类的约定。并发发送时，失败甚至可以先于接收端的断开通知到达。

Starlette 0.50.0 根据作用域中的 `asgi.spec_version` 选择流式响应路径。旧分支让发送任务和断线侦听任务并发执行。新分支沿发送路径处理 OSError。这里的 2.3 与 2.4 指 HTTP 子规范，作用域里另一个字段 `asgi.version` 在两次实验中都为 3.0。

{{fig:peer-notify|上方在迭代器等待下一次产出时取消任务。下方在调用者发送已取出的内容时失败。两条路径都结束了响应调用，却不一定都已进入迭代器的清理代码。}}

下面实际运行 Python 3.12.16、Starlette 0.50.0 和 AnyIO 4.11.0。用内存函数代替服务器。第一次只在收到第一段正文之后通知断开，第二次在发送第一段正文时直接抛出 BrokenPipeError。生成器在第一次产出后若被再次拉取，会停在一个始终不置位的事件上。三秒超时仅防测试挂死。

```bash
python - <<'PY'
import asyncio
from contextlib import aclosing
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse

async def run(version):
    pulled = asyncio.Event()
    ended = asyncio.Event()
    def scope():
        return {"type":"http", "asgi":{"version":"3.0", "spec_version":version}}
    async def generate():
        try:
            yield b"first"
            await asyncio.Event().wait()
        finally:
            ended.set()
    async def receive():
        await pulled.wait()
        return {"type":"http.disconnect"}
    async def send(event):
        if event["type"] == "http.response.body":
            pulled.set()
            if version == "2.4":
                raise BrokenPipeError("test")
    async with aclosing(generate()) as stream:
        res = StreamingResponse(stream)
        outcome = "返回"
        try:
            await asyncio.wait_for(res(scope(), receive, send), timeout=3)
        except ClientDisconnect:
            outcome = "断开异常"
        print(version, outcome, "响应结束", ended.is_set())
    print(version, "显式清理后", ended.is_set())
    assert ended.is_set()

asyncio.run(run("2.3"))
asyncio.run(run("2.4"))
PY
```

```output
2.3 返回 响应结束 True
2.3 显式清理后 True
2.4 断开异常 响应结束 False
2.4 显式清理后 True
```

先看第一个布尔值。旧分支收到断开通知，流式任务正等待下一段，取消使生成器展开调用栈，运行 finally。新分支拿到第一段后，生成器暂停在 yield 处。发生异常的调用栈属于外侧 send，响应将异常转换成 ClientDisconnect。此时仍持有生成器引用，读取到的结束标志为 False。

`aclosing` 退出时显式等待异步迭代器的 aclose。两次最后都能读到 True。这个实验没有运行网络服务器，也没有模拟通用的任意事件次序。它证明的是在给定框架版本与两个确定交错下，把「响应调用返回」当作「迭代器必已清理」会漏掉一个实际分支。

## 第一段正文还没有生成，清理能否生效

把连接失败提前一步。网关在建立流之前已经占了一个名额，第一次取结果之前就决定放弃。有人打算把所有释放代码都挪入生成器的 finally，再给生成器套上刚才的 aclosing。这个方案有个前提，生成器必须已经执行到保护范围内。

{{fig:peer-owner|名额在外层取得。首次拉取前就退出时，迭代器内部从未运行。把名额交给覆盖整个申请区间的外层管理，才有机会在两种路径上都清理。}}

以下仅用标准库。第一列表示有无实际开始迭代，第二列表示名额是否由外层上下文持有和归还。集合中的 A 代表尚未归还的本地名额。每一组都创建全新的集合。

```python
import asyncio
from contextlib import aclosing, asynccontextmanager

async def test(started, outer):
    active = set()
    trace = []
    @asynccontextmanager
    async def booking():
        active.add("A")
        try:
            yield
        finally:
            if outer:
                active.discard("A")
                trace.append("外层释放")
    async def tokens():
        try:
            yield "文本"
        finally:
            trace.append("迭代器清理")
            if not outer:
                active.discard("A")
    async with booking():
        async with aclosing(tokens()) as stream:
            if started:
                await anext(stream)
    print(started, outer, trace, len(active))
    assert bool(active) == (not started and not outer)

for ran in (False, True):
    for own in (False, True):
        asyncio.run(test(ran, own))
```

```output
False False [] 1
False True ['外层释放'] 0
True False ['迭代器清理'] 0
True True ['迭代器清理', '外层释放'] 0
```

第一行的空列表最关键。构造异步生成器对象不会立即执行其函数体。第一次取值之前关闭它，内部的 try 和 finally 都没有进入。第三行看起来完全正常，所以只测「生成了一半再取消」无法发现这个问题。把申请和释放放在同一层之后，未开始的请求也能走到外层退出。

如果可以把资源申请推迟到迭代器内部，让它第一次被拉取时才申请，退出前没有发生申请也就无需归还。对于已经在上游排队、占用远端资源的请求，需要向上找到真正分配它的组件。上面集合的 discard 只演示本地所有权。

## 把清理协议延伸到模型引擎

为每次生成分配一个独立的尝试编号。正常完成和主动停止都写入同一个终态记录。停止交付后若已经拿到引擎句柄，就向调度器请求取消，并保留待确认的记录。调度器确认这次尝试不会再被调度，相关资源可以归还，才把对应额度计为可再次分配。多个清理入口需要能重复到达，不能因此多归还一次。

若取消发生在提交之后、句柄返回之前，按尝试编号追查提交结果。若响应任务已经被取消，负责追查的工作需要有独立生命周期、超时和收尾记录。无限期屏蔽取消会拖住停机流程。超过预算时把尝试移交给可追查的回收队列，并把未确认占用算入容量，详见[服务排空]({{base}}/project/inference-deployment/graceful-drain/)。

## 自测与失败定位

请先预测把第二段程序里的 `await anext(stream)` 移除，哪两行会改变。原先后两行都失去迭代器清理记录，其中名额由迭代器持有的一行还会新增一个遗留占用。若只查最后一次迭代，就可能把前面的失败覆盖掉。

接入自己的服务后，固定一个生成槽和一对短请求。让 A 分别在首段前、首段发送时、段间等待时和正常结束后断开。每轮都要能查到 A 的唯一终态，待确认计数在预先设定的回收时限内归零，B 在有效容量恢复后顺利完成。若响应日志结束而没有取消记录，查响应生命周期。若取消已提交却仍有解码记录，查调度器处理周期和编号关联。若调度器已经确认，额度仍未恢复，查网关对终态的消费和重复通知处理。
