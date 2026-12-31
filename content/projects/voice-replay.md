---
title: 打断以后，播放器又说了多少毫秒
date: 2026-12-26
status: done
summary: 调整音频帧长、检测延迟和排队深度，复算首音、打断后的残余播放及重连时没有连续交付的内容。
stack: [Python, 标准库]
tags: [实时语音, 打断, 重连, 序列号]
chapters: ["11.6", "11.7", "9.8"]
ran: Python 3.12.16
lab:
  predict:
    question: "检测延迟不变，播放缓冲从 40 增至 80 ms，打断后还会多听多久？"
    choices: ["没有变化", "多听 40 ms"]
    answer: 1
    explain: "示例按 20 ms 对齐音频帧。停止信号到达时，缓冲区里还有排队的声音，残余播放由 87 增至 127 ms。"
  order: 9
  topic: inference-deployment
  related: voice-barge
  minutes: 25
  source: "2410.00037"
---

## 把第一包、第一声和最后一声分开

把用户说完话设为第 1000 毫秒。旧回答的第一包音频在 1120 毫秒交给播放器，排队后先放约一百毫秒静音，再放六百毫秒有声内容。第 1433 毫秒，用户开口纠正。检测器要经过一段时间才能识别，播放器在下一个帧边界停止继续提交，硬件里已有的一小段仍会播放。

这是一次**合成事件回放**。声音区间由测试清单直接给定，没有采集声音或运行语音模型。假设帧边界从零起算，帧长只能是 10、20 或 40 毫秒。缓冲时长表示已经交给设备、来不及撤回的队列。

## 先算两条时间线

默认参数下，第一个有声样本在 1120 + 40 + 100 = 1260 毫秒出现。相对于用户停顿，首音等了 260 毫秒。打断信号到 1478 毫秒才被确认，再等到 1480 毫秒的帧边界，设备里还留有 40 毫秒。实际停下时已经是 1520 毫秒，多播放了 87 毫秒。

接下来检查没有声音的响应。它的首音时间应为空，不能用零把它填成最快的样本。最后一组输入模拟同一回答断线重连，预计八帧，第二次收到的相同编号只计一次。第 6 帧先到也不能越过缺失的第 5 帧。

<div data-bench="voice-replay"></div>

## 下载后改变一个参数

```bash
python voice-replay.py
python voice-replay.py --frame 10 --detect 15 --buffer 10
python voice-replay.py --frame 40 --detect 45 --buffer 80
```

以下输出依次给出首音延迟、打断后仍有声的时长，以及重连后的下一期待帧号、重复数、尚未跨过缺口的帧号列表与尾部时长。所有时间均为毫秒。

```python
import argparse
from math import ceil

parser = argparse.ArgumentParser()
parser.add_argument("--frame", type=int, choices=(10, 20, 40), default=20)
parser.add_argument("--detect", type=int, default=45)
parser.add_argument("--buffer", type=int, default=40)
args = parser.parse_args()
f, detect, queued = args.frame, args.detect, args.buffer
if min(detect, queued) < 0 or max(detect, queued) > 1000:
    parser.error("delay out of range")

def ceil_frame(t):
    return ceil(t / f) * f

def heard(silence, duration, interrupt=None):
    start = 1120 + queued + ceil_frame(silence)
    end = start + ceil_frame(duration)
    stop = end if interrupt is None else min(
        end, ceil_frame(interrupt + detect) + queued)
    if stop <= start or not duration:
        return None, 0
    after = 0 if interrupt is None else max(0, stop - max(start, interrupt))
    return start - 1000, after

print("正常", heard(100, 600))
print("打断", heard(100, 600, 1433))
print("全静音", heard(300, 0))

def receiver(packets, total):
    backlog, cursor, dup = set(), 0, 0
    for i in packets:
        assert 0 <= i < total
        if i < cursor or i in backlog:
            dup += 1
            continue
        backlog.add(i)
        while cursor in backlog:
            backlog.remove(cursor)
            cursor += 1
    return cursor, dup, sorted(backlog)

data = [0, 1, 3, 1, 2, 3, 4, 6]
cursor, dup, late = receiver(data, 8)
print("重连", cursor, dup, late, "未连续交付毫秒", (8-cursor)*f)
assert receiver(data + [5, 7], 8)[0] == 8
```
```output
正常 (260, 0)
打断 (260, 87)
全静音 (None, 0)
重连 5 2 [6] 未连续交付毫秒 60
```

## 让边界条件暴露出来

把缓冲设为零、检测设为零。第 1433 毫秒落在一帧中间，因此仍会有帧对齐产生的等待。再把缓冲改为 300 毫秒，首音可能迟于打断。脚本按真实交集统计打断后的有声部分，没有把前面的静音算进去。若停止点早于第一声，首音会返回空值。

最后补发第 5 和 7 帧，脚本断言八帧全部连续。原始录音缺了两帧，播放器当时却有三帧无法连续交付。这两个数各自有用，不能用缺包率代替尾部损失。试着把收到但尚未播放的第 6 帧从暂存集合移除，再看断言能否通过。

## 交付记录

保留参数与三组输出，在[完整的打断时序]({{base}}/project/inference-deployment/voice-barge/)中核对时钟边界，再到[重连时的连续交付]({{base}}/project/inference-deployment/audio-resume/)检查新会话和旧包混合时应如何处理。若接入真实设备，手工标注首个有效声音和打断起点，单独说明设备输出时刻是估计值还是从回环录音获得。
