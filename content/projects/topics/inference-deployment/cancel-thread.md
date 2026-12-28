---
title: 请求已经超时，阻塞线程为什么还在消耗名额
summary: 把同步推理封装进异步服务，故意停在线程已开始却尚未返回的位置。取消等待者后直接检查名额，再把释放动作绑定到底层执行完成的通知。
points:
  - 在确定的时序上复现提前归还并发额度
  - 分清等待任务、执行线程和远端任务各自的完成条件
  - 为提交失败、排队取消和运行中取消设计回收验证
src: "[Python 3.12 的 Future 与线程池](https://docs.python.org/3.12/library/concurrent.futures.html) · [asyncio 任务取消和 to_thread](https://docs.python.org/3.12/library/asyncio-task.html) · [跨线程通知事件循环](https://docs.python.org/3.12/library/asyncio-eventloop.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/disconnect-abort, inference-deployment/graceful-drain, inference-deployment/admission-control, inference-deployment/retry-budget]
tags: [线程池, 异步服务, 超时, 请求取消, 并发控制]
---

## 只允许一个同步调用，为什么能看到两个

图像预处理、语音识别或老版本模型客户端只提供阻塞接口。网关用 asyncio.to_thread 把同步函数交给线程池，同时套一个计数为一的信号量，希望设备上始终只有一份工作。正常测试看起来很稳。用户开始取消慢请求，工作线程数和设备占用却一起增加。

先明确要限制的资源。假如服务目标是最多有一个协程等待结果，那么在协程退出时释放信号量很合理。假如目标是最多有一个同步函数在访问设备，就需要知道这个函数是否确实已经返回。仅凭调用它的协程有没有退出，无法得到后一项事实。

## 把线程停在最容易误判的瞬间

下面使用 Python 3.12.16 标准库。工作函数先向事件循环报告「已开始」，再等待一个只有测试主流程才能打开的闸门。这样取消发生时，工作已经进入线程，且一定还没通过闸门。超时只作为测试异常时的保险。整个过程不需要根据 sleep 长度猜测任务次序。

{{fig:cancel-gap|同步函数跨过启动点后保持运行。等待任务被取消，异步上下文退出并归还信号量。这一段时间里，新请求已经有资格再次进入。}}

```python
import asyncio
from threading import Event

async def run():
    started = asyncio.Event()
    release, done = Event(), Event()
    gate = asyncio.Semaphore(1)
    loop = asyncio.get_running_loop()

    def blocking():
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError
        loop.call_soon_threadsafe(done.set)

    async def submit():
        async with gate:
            await asyncio.to_thread(blocking)

    handle = asyncio.create_task(submit())
    try:
        await asyncio.wait_for(started.wait(), 2)
        handle.cancel()
        try:
            await handle
        except asyncio.CancelledError:
            pass
        print("调用已撤", handle.cancelled(), "可再准入", not gate.locked(), "工作仍在", not done.is_set())
    finally:
        release.set()
    print("实际收尾", await asyncio.to_thread(done.wait, 2))

asyncio.run(run())
```

```output
调用已撤 True 可再准入 True 工作仍在 True
实际收尾 True
```

第一行三个条件同时成立。等待的任务已经取消，信号量允许再次获取，原工作却还没有完成。只有测试主动放开闸门，才得到第二行的完成通知。程序刻意没有提交第二项。若线程池有多个空闲执行位置，新调用就可能与旧调用重叠。线程池如果只有一个工作线程，新提交的任务仍可能在队列里积累。

此处用两个种类的事件。同步线程等待 threading.Event，避免在工作线程直接运行事件循环的等待逻辑。通知 asyncio.Event 则借助 call_soon_threadsafe 回到原来的循环。直接在异步请求里执行阻塞的 wait 会连负责打开闸门的协程一起卡住。

## 在谁身上注册结束回调

线程池 submit 返回的 concurrent.futures.Future 表示实际提交给池的工作。线程尚未开始时，取消可能成功。线程已经在执行时，cancel 无法强制停止该函数。用 asyncio.wrap_future 可以让协程等待它。两个对象的状态在取消路径上有区分，外层已经结束等待，底层仍可能处于 running。

把执行名额绑定在底层 Future 上。提交之前取得名额。如果 submit 直接失败，在异常路径归还。如果提交成功，只让底层完成通知负责归还。请求任务仍然可以取消等待，无需因为客户端离开就一直阻塞到设备返回。

{{fig:cancel-owner|提交前只有调用方持有名额。提交失败由调用方归还。提交成功后交给实际工作的完成回调，即使等待者退出，也不再从请求路径退款。}}

第二个实验保留同样的闸门，显式创建线程池。`finish` 回到事件循环之后才操作信号量。实际任务可能很快完成，甚至在注册完成回调之前就已经完成。Future 提供的回调注册语义也覆盖这种情况。

```python
import asyncio
from threading import Event
from concurrent.futures import ThreadPoolExecutor

async def run(pool):
    loop = asyncio.get_running_loop()
    gate = asyncio.Semaphore(1)
    started, returned = asyncio.Event(), asyncio.Event()
    release = Event()

    def work():
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError("worker")
        return 7

    def finish(handle):
        gate.release()
        returned.set()

    await gate.acquire()
    try:
        actual = pool.submit(work)
    except BaseException:
        gate.release()
        raise
    actual.add_done_callback(lambda f: loop.call_soon_threadsafe(finish, f))
    waiting = asyncio.wrap_future(actual)
    try:
        await asyncio.wait_for(started.wait(), 2)
        waiting.cancel()
        try:
            await waiting
        except asyncio.CancelledError:
            print("等待已撤", actual.running(), "名额仍占用", gate.locked())
    finally:
        release.set()
    await asyncio.wait_for(returned.wait(), 2)
    print("工作结果", actual.result(), "可再准入", not gate.locked())

with ThreadPoolExecutor(max_workers=1) as pool:
    asyncio.run(run(pool))
```

```output
等待已撤 True 名额仍占用 True
工作结果 7 可再准入 True
```

第一行等待已撤，底层工作还在运行，名额仍然被占用。放开闸门，实际函数返回 7，完成回调归还名额。最后一行用实际结果核对了这次执行确实发生。若把回调注册在 waiting 上，等待对象的取消就可能再次造成提前归还。

该实验使事件循环保持运行直到回调已处理。服务停机时要遵守同一条件。先停止新提交，跟踪所有已接受工作的完成通知，处理剩余记录之后再关闭循环和相关执行器。如果先关闭循环，工作线程即使正常完成，投递回原循环也可能失败。

## 不要让异常随请求一起消失

示例在最后显式读取了 actual.result。正式服务里，请求离开后通常已经没有人继续等待。完成回调需要区分排队期间取消、正常返回和工作抛错，并把结果交给有界的记录通道。已取消的 Future 不应照常求结果。记录异常本身也可能出错，应确保释放名额的路径仍会运行。

再考虑一个构造负载。每秒新到达 4 次调用，用户最多等 1 秒，底层每次固定占用 8 秒且不支持主动停止。若所有请求都能立即开始，稳定后同时需要约 32 个执行位置，而按等待时间只会估到 4 个。这是假设持续到达和无限启动能力的占用推演。真实线程池若只有 8 个位置，理想完成速率也只有每秒 1 次，剩余流量会积压、过期或被拒绝。

限制提交和限制执行是两件事。即使底层池大小正确，仍要限制等待提交的总量，记录排队时间并在真正提交之前检查剩余预算。已过期的请求若还会触发[自动重试]({{base}}/project/inference-deployment/retry-budget/)，需要按原始业务请求追踪多次尝试占掉的实际资源。

## 三处反例与可执行验收

| 注入点 | 期望看到的证据 | 若未满足，先查哪里 |
| --- | --- | --- |
| 使用已关闭的池提交 | 提交报错，名额恢复，回调没有注册 | 获取名额到 submit 之间的异常路径 |
| 先占住唯一工作线程，再取消排队项 | 底层取消成功时函数体从未开始，名额只归还一次 | 是否同时在请求退出和完成回调释放 |
| 线程已经运行时取消 | 闸门打开之前不能再次准入，完成通知处理后可以 | 回调是否绑错了 Future |

再把正常返回 7 改成抛出一个本地异常，检查终态有记录，名额仍然恢复。运行中取消的方案不能代替真正的停止能力。若底层支持协作取消，可以在分块之间检查终止标记。若某个同步调用可能永久挂住，则需要独立的执行边界和故障恢复方案。

最后核对接口中的「返回」意味着什么。若同步函数只负责把任务投递给远端模型队列，返回的是任务编号，以上方案只保证提交阶段并发受控。设备执行名额还要跟随远端的完成或取消确认，和[流式断线回收]({{base}}/project/inference-deployment/disconnect-abort/)中的引擎终态对齐。
