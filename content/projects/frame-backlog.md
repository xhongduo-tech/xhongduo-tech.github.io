---
title: 实时视频只取最新帧，会错过哪一次闪光
date: 2026-12-27
status: done
summary: 回放 20 帧同一段视频，比较顺序排队与覆盖旧帧。分别核算输出时的画面年龄、短事件命中和告警时限。
stack: [Python, 标准库]
tags: [实时推理, 多模态, 队列, 时延, 视频]
chapters: ["11.7", "11.10", "9.8"]
ran: Python 3.12
lab:
  predict:
    question: "每 40 ms 到一帧，推理从 60 加速到 40 ms。只取最新帧，还会错过第 2 帧的一次闪光吗？"
    choices: ["仍会漏掉", "可以看到"]
    answer: 1
    explain: "推理刚好赶上到达节拍，每帧都能立即开始处理。原来耗时 60 ms 时，第 2 帧会被更新的一帧覆盖。"
  order: 14
  topic: llm-inference
  related: modality-clock
  minutes: 25
---
## 一次非常短的事件

相机每 40 ms 交付一帧，从编号 0 开始，共 20 帧。一个指示灯只在第 2 帧亮起，采集时刻为 80 ms。单个推理槽处理一帧要 60 ms，执行中不可抢占。假设画面一到就能解码，模型只要处理到亮灯帧就一定能认出。把识别误差暂时拿掉，单看排队是否让事件消失。

屏幕显示的结果有多旧，按“输出完成时间减去该帧采集时间”计算。告警是否及时，按“首次识别亮灯的完成时间减去亮灯开始时间”计算。前者有很多观测值，后者在整个事件漏检时根本没有观测值。把漏检记成 0 ms 会奖励从未报告过的系统。

## 跟踪第 120 毫秒

顺序队列逐帧处理。前两帧分别在 60、120 ms 完成。此时第 2 帧已等了 40 ms，第 3 帧也刚好到达。约定同一时刻先把到达事件入队，再选下一帧。顺序队列选第 2 帧，180 ms 报警，距离亮灯 100 ms。

另一种策略只保留最新的一帧待处理。第 3 帧挤掉了第 2 帧，直接开始推理。后面没有一帧再亮灯。尽管屏幕上的图像更新，这次事件已经无法从处理结果中找回。

只把同一时刻的顺序对调，先选下一帧，再登记刚到的新帧。第 120 ms 选到的就会是第 2 帧，事件能被看到。两份记录的时间戳完全相同，结果却相反。复盘时还要保留同一时刻的入队与取帧次序。

<div data-bench="frame-backlog"></div>

把亮灯持续时间从一帧改成两帧。最新帧策略现在也会识别亮灯。它用的是 120 ms 采集的第 3 帧，输出时画面年龄为 60 ms，告警延迟却是 100 ms。若业务规定从首次亮灯算起最多允许 80 ms，两种策略都未达标。

## 按帧回放到队列排空

程序在推理槽空闲时审视所有已到达帧，保留队首或最后一帧。结束采集后继续排空。两种策略都要接受尾部积压的检验。

```python
from collections import deque

def replay(ms=60, first=2, span=1, newest=False):
    pending = deque()
    i = t = 0
    seen, ages = [], []
    alert = None
    while i < 20 or pending:
        if not pending:
            t = max(t, 40*i)
        while i < 20 and 40*i <= t:
            pending.append(i)
            i += 1
        if newest:
            while len(pending) > 1:
                pending.popleft()
        frame = pending.popleft()
        t += ms
        seen.append(frame)
        ages.append(t-40*frame)
        if first <= frame < first + span and alert is None:
            alert = t-40*first
    return len(seen), max(ages), alert

for mode in (False, True):
    print(mode, replay(newest=mode), replay(span=2, newest=mode))
assert replay(ms=40) == replay(ms=40, newest=True) == (20, 40, 40)
assert replay(ms=30, newest=True) == (20, 30, 30)
```

```output
False (20, 440, 100) (20, 440, 100)
True (14, 80, None) (14, 80, 100)
```

## 什么时候必须保留旧帧

**验收**　把亮灯起始帧改为 3，持续一帧。最新帧策略应在 180 ms 给出结果，顺序策略到 240 ms 才给出。两者的告警延迟分别为 60、120 ms。把处理耗时改为 40 ms，检查两条路径何时重新一致。

实际系统可在覆盖队列之前加一条轻量事件检测支路，触发后保留短缓冲。验收时让亮灯起点相对推理周期滑动，统计所有标注事件的命中率、按时命中率和漏检数。检测支路也会漏，仍需在采集端留标注。对照 [GStreamer 的队列与丢弃策略](https://gstreamer.freedesktop.org/documentation/coreelements/queue.html) 和[音画时钟对齐]({{base}}/project/llm-inference/modality-clock/)，再把解码、网络乱序和跨帧模型状态逐项加回来。
