---
title: 慢读者拖住了同批请求，缓冲区究竟该给多大
summary: 在同一事件循环重现慢流塞满独立队列后快流也不再前进的故障，再按编码后的字节重算预算，补上已经出队却还没发完的那一段。
points:
  - 复现共享分发路径上的队头阻塞
  - 给队列项数、单条大小和总字节分别设限
  - 通过取消中途发送验证额度归还
src: "[Python 3.12 的 asyncio.Queue](https://docs.python.org/3.12/library/asyncio-queue.html) · [StreamWriter.drain](https://docs.python.org/3.12/library/asyncio-stream.html) · [ASGI HTTP 发送约定](https://asgi.readthedocs.io/en/stable/specs/www.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/disconnect-abort, inference-deployment/stream-flush, inference-deployment/admission-control, inference-deployment/stream-contract]
tags: [背压, 流式响应, 缓冲区, 内存预算, 队头阻塞]
---

## 明明每条请求都有自己的队列

一次批量解码得到四轮增量，A 的客户端网络很慢，B 的客户端正常。分发器每一轮先把 A 的增量放到 A 队列，再把 B 的增量放到 B 队列。每条流都有独立的发送任务，队列也设置了上限。此时 B 的下一次送达还会依赖 A 吗？

要沿代码中的每一处等待看过去。若分发器只有一个协程，它在向 A 的满队列写入时挂起，连 B 的入队操作都到不了。增加发送任务数量不会直接改变这个依赖。扩大 A 的队列能把问题推迟到更晚，代价是保留更多尚未消费的结果。

## 让第一处等待稳定地出现

在 Python 3.12.16 的 asyncio 中构造一个没有消费者的慢队列，只能放一条。快队列可一次装下全部四轮，因此不用依赖消费者调度。第一轮编号为 0，第二轮开始前设置一个事件用于观察。这两次都在同一个循环中运行，分发器中没有额外的主动让出。

{{fig:backlog-dispatch|第一轮两条流都入队。第二轮分发器先尝试向慢队列再放一项，左侧的等待使右侧明明有空位的快队列也只收到一项。}}

```python
import asyncio

async def test(block):
    slow, fast = asyncio.Queue(1), asyncio.Queue(4)
    at_second = asyncio.Event()
    closed = False

    async def dispatch():
        nonlocal closed
        for token in range(4):
            if token == 1:
                at_second.set()
            if not closed:
                if block:
                    await slow.put(token)
                else:
                    try:
                        slow.put_nowait(token)
                    except asyncio.QueueFull:
                        closed = True
            await fast.put(token)

    task = asyncio.create_task(dispatch())
    try:
        await asyncio.wait_for(at_second.wait(), 2)
        print("阻塞发送", block, "慢队列", slow.qsize(), "快队列", fast.qsize(),
              "分发完成", task.done(), "慢流终止", closed)
        if block:
            for i in range(4):
                value = await asyncio.wait_for(slow.get(), 2)
                assert value == i
        await asyncio.wait_for(task, 2)
        print("快流交付", [fast.get_nowait() for _ in range(4)])
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

asyncio.run(test(True))
asyncio.run(test(False))
```

```output
阻塞发送 True 慢队列 1 快队列 1 分发完成 False 慢流终止 False
快流交付 [0, 1, 2, 3]
阻塞发送 False 慢队列 1 快队列 4 分发完成 True 慢流终止 True
快流交付 [0, 1, 2, 3]
```

阻塞组在快队列只有一项时停下。观察完再由测试逐一取走慢队列的四项，快队列才能拿到全部结果。对照组遇到满队列时把慢流记为终止，跳过它以后的入队操作，快流已在观察前完成四轮。这里依靠标准库 Queue 在有空间时直接入队的执行顺序，给中间加上异步日志或跨线程的生产者就需要另设同步点。

对照中终止位只是一个标记。现实里还要把停止信号送给发送任务和推理端。若把唯一的结束标志排到同一个已满队列里，分发器又会走回原先的等待路径。可用独立的控制信号唤醒发送者，并要求它在取下一段正文前检查终态。连接已无法写入时，终止原因应由服务记录保存。

## 一项究竟有多少字节

若模型把字词逐个返回，而网关还会合并增量、序列化为 JSON、附带候选概率或引用记录，一项很难对应一个固定长度。先做一个明确的容量上界。假设每条连接最多积压八个独立字节块，每块最多 16 KiB，同时允许 4096 条连接。单是队列中的正文就能占用 512 MiB。这还没算对象、队列节点、在途段和下游缓冲。

下面使用更小的教学预算。最多四项，总共 100 字节，按 UTF-8 编码后的长度计费。每一行分别输出已经容纳的项数、已用字节、首个放不下的块长。程序只检查前缀，遇到放不下的块就停，避免越过中间的内容继续发送。

```python
def fit(parts, slots, capacity):
    n = used = 0
    for part in parts:
        size = len(part.encode())
        if n+1 > slots or used+size > capacity:
            return n, used, size
        n += 1
        used += size
    return n, used, None

for parts in [["a"*20]*4, ["字"*20]*4, ["字"*40], ["ab", "字"*30, "c"]]:
    print(fit(parts, 4, 100))
print("只按项数预算", 4096 * 8 * 16384 // 2**20, "MiB")
```

```output
(4, 80, None)
(1, 60, 60)
(0, 0, 120)
(3, 93, None)
只按项数预算 512 MiB
```

20 个 a 只占 20 字节，20 个「字」要 60 字节。两项就会超出总量。单条 40 个「字」即使面对空队列也永远放不进去，单纯等待可用额度会死等。最后一组 2、90、1 字节都能放下，说明在这种输入分布里用固定的平均块长很容易误判。

接到服务上，应从序列化后的待发送字节取长度。若允许拆分，先确认传输协议是否允许把同一事件分成若干次写入，接收端是否能处理拆开的多字节字符。若依赖事件级签名、原子更新或固定帧格式，就需要在上游限制单事件大小，或对超限结果给出明确错误。

## 从取走到发完，还有一笔占用

发送协程执行 get 后，队列项数减少，但它仍然持有正在写出的那个块。假设每条流只允许一个发送任务，最多同时持有四个排队块和一个在途块。如果预算本来要覆盖整个应用交付阶段，却在 get 时就退款，会多放进至少一段。

{{fig:backlog-credit|100 字节额度中，第一段 70 字节已经由发送协程取走。若只查排队项数，会允许再发 40 字节，实际合计超过上限 10 字节。}}

下面用一个不会自行完成的事件代替发送等待，在该位置主动取消发送任务。`pending` 从接受正文一直计到发送作用域退出。准入检查、增加计数和入队之间没有 await，且仅由同一事件循环操作。这个条件使示例无需额外的互斥锁。

```python
import asyncio

async def run():
    q = asyncio.Queue(4)
    busy = asyncio.Event()
    pending = 0

    def offer(data):
        nonlocal pending
        if pending + len(data) > 100 or q.full():
            return False
        pending += len(data)
        q.put_nowait(data)
        return True

    async def sender():
        nonlocal pending
        chunk = await q.get()
        try:
            busy.set()
            await asyncio.Event().wait()
        finally:
            pending -= len(chunk)
            q.task_done()

    first = offer(bytes(70))
    task = asyncio.create_task(sender())
    await asyncio.wait_for(busy.wait(), 2)
    print(first, "排队项", q.qsize(), "在途字节", pending, "再放 40", offer(bytes(40)))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.wait_for(q.join(), 2)
    print("清理后", pending, q.qsize())

asyncio.run(run())
```

```output
True 排队项 0 在途字节 70 再放 40 False
清理后 0 0
```

队列长度已经为零，再放 40 字节仍被拒绝。取消完成后，已接受的项既归还 70 字节，也与一次 task_done 配对。这里的 join 只验证队列的未完成项记账，不能据此宣布用户已经看到了文字。若还有排队项，退出时应逐个处理或显式放弃，并对应释放每项的额度。

实际发送还要分层观察。使用 asyncio 的 StreamWriter 时，drain 围绕传输缓冲水位工作。使用 ASGI 时，send 返回表明服务器按约定处理到发送缓冲。更下游的内核、代理和客户端各有独立状态。若服务商承诺用户可见延迟，还得在客户端记录可解析事件的时间。

## 选择何时停止慢流

允许增量丢失的进度预览可以只保留最新快照。只能向后追加的回答如果丢掉一块，后面的内容很可能已经失去含义。可以给它有限的积压宽限期，超过时按[断线回收流程]({{base}}/project/inference-deployment/disconnect-abort/)停止上游，再按产品约定提示重试或从明确的事件序号续传。若引擎允许单请求暂停，还应限制暂停期间的设备缓存占用。

用三条验收线检查策略。把快流的四个序号逐个比对，慢流超限时快流仍应完整有序。记录每次准入后的已用字节，任何时刻都不能超过预设额度，超大单段必须有立即可走的拒绝分支。最后在发送中断、队列已满和正常收尾三处分别结束任务，所有未完成项和预约字节都要回到基线。若这些都通过而进程内存仍持续增长，再核查序列化副本、任务引用和与应用分离的传输缓冲。
