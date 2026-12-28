---
title: 查回第 170 毫秒的画面，为什么抓到了未来帧
summary: 在内存中编码一段七帧变帧率视频，观察包的解码顺序、帧的呈现时间与末尾排空。对比按帧号估算、按关键帧跳转和按时间戳选证据三条路径。
points:
  - 复现解码顺序与呈现顺序不一致
  - 按目标时刻回查已呈现的画面
  - 区分离线可查与在线可用
src: "[FFmpeg 的 AVPacket 时间戳定义](https://ffmpeg.org/doxygen/trunk/structAVPacket.html) · [PyAV 16.0.1 的解封装、排空和跳转](https://github.com/PyAV-Org/PyAV/blob/v16.0.1/av/container/input.pyx) · [PyAV 的时间单位](https://pyav.org/docs/stable/api/time.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/modality-clock, llm-inference/streaming-chunks, llm-inference/vision-budget, llm-inference/media-cache]
tags: [实时视频, 时间戳, PyAV, 变帧率, 采样]
---

## 用户问的是“刚才”，采样器取的是“接下来”

桌面录屏在 80 毫秒时仍显示旧选项，210 毫秒才切到新选项。语音里的指代发生在 170 毫秒。复盘系统却把 250 毫秒的截图交给了模型。那张图上的新选项确实存在，模型也准确读出了文字，为什么记录仍然错了？

采样器拿到名义帧率 25 帧每秒，把 170 除以 40 向下取整，按从零开始的第 4 帧去取。录屏前面有三帧出现在 0、40、80 毫秒。后面因为更新时间不均匀，接下来两帧出现在 210 和 250 毫秒。**帧号是在数出现次数，时间戳才描述画面应何时呈现。**

本页先约定一个问题。只根据录制内容，选一张目标时刻之前或恰好当时已经开始呈现的画面。若候选太旧，宁可返回缺失。这个约定适合复盘当时可见的内容。制作视频摘要允许借用后续镜头，是另一种任务。

## 一个包可能描述未来要呈现的画面

FFmpeg 区分 `dts` 与 `pts`。前者对应解码时间戳，后者对应呈现时间戳。使用双向预测时，解码较早呈现的画面可能需要先取得后续参考画面。因此在包流中先遇到 210 毫秒的内容，随后才遇到 40 毫秒的内容，是可能出现的正常顺序。直接按解封装出来的包序抽样，无法可靠表示画面出现的先后。

{{fig:vfr-order|上排按实测压缩包顺序标注 PTS，下排按解码器返回画面的顺序排列。连接线追踪同一个呈现时刻，横向间距只代表次序。}}

时间戳是整数，单位由相应对象的 `time_base` 给出。对任一有有效时间戳的帧，在其媒体时间线上对应的秒数是 `frame.pts × frame.time_base`。编码器提交的单位、容器最终采用的单位和另一路音频的单位可能不同。程序用有理数计算，最后才换成便于显示的毫秒。

## 不依赖外部素材的编解码实验

在已安装 NumPy 与 PyAV 且 FFmpeg 构建含 `libx264` 编码器的终端执行。本机采用 Python 3.12.16、NumPy 2.3.5、PyAV 16.0.1 与 libavcodec 62.11.100。程序构造七张亮度不同的合成帧，在内存中写入 MP4 后读回。没有打开摄像头、采集声音或运行视觉模型。

```bash
python - <<'PY'
from fractions import Fraction
from io import BytesIO
import av
import numpy as np

times = [0, 40, 80, 210, 250, 340, 380]
clock = Fraction(1, 1000)
buf = BytesIO()
with av.open(buf, "w", format="mp4") as output:
    track = output.add_stream("libx264", rate=25)
    track.width, track.height = 64, 64
    track.pix_fmt = "yuv420p"
    track.codec_context.time_base = clock
    track.options = {"x264-params": "bframes=2:b-adapt=0:scenecut=0"}
    for i, t in enumerate(times):
        pixels = np.full((64, 64, 3), i * 24, np.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.time_base, frame.pts = clock, t
        for packet in track.encode(frame):
            output.mux(packet)
    for packet in track.encode(None):
        output.mux(packet)

def ms(v, base):
    if v is None:
        raise ValueError("时间戳缺失")
    t = v * base * 1000
    assert t.denominator == 1
    return int(t)

buf.seek(0)
seen, packets, drained = [], [], []
with av.open(buf) as source:
    for pkt in source.demux(video=0):
        if pkt.size > 0:
            packets.append((ms(pkt.dts, pkt.time_base), ms(pkt.pts, pkt.time_base)))
        for frame in pkt.decode():
            t = ms(frame.pts, frame.time_base)
            seen.append(t)
            if pkt.size == 0:
                drained.append(t)
print("包序 (DTS, PTS)", packets)
print("帧序", seen)
print("尾部排空", drained)
assert seen == times

buf.seek(0)
with av.open(buf) as source:
    stream = source.streams.video[0]
    target = Fraction(170, 1000)
    tick = int(target / stream.time_base)
    source.seek(tick, stream=stream, backward=True, any_frame=False)
    candidates = []
    for frame in source.decode(stream):
        t = ms(frame.pts, frame.time_base)
        candidates.append(t)
        if t > 170:
            break
    print("从关键帧向前解码", candidates)
    assert max(t for t in candidates if t <= 170) == 80
PY
```

```output
包序 (DTS, PTS) [(-80, 0), (-40, 210), (0, 40), (40, 80), (80, 380), (210, 250), (250, 340)]
帧序 [0, 40, 80, 210, 250, 340, 380]
尾部排空 [340, 380]
从关键帧向前解码 [0, 40, 80, 210]
```

第一行每个元组依次是包的 DTS 和 PTS，单位毫秒。负的起始 DTS 在这个有重排的例子中是正常现象。不要看到负数就删除前几个包，按包的 PTS 强行排序再交给解码器也会破坏原有依赖关系。解码器输出的画面依次回到原始时间线。

最后两个画面在排空时才返回。程序写入时用 `encode(None)` 取完编码器中的剩余包，读入时也把 `demux` 产生的末尾空包交给解码器。若为了「清理无效包」直接跳过空包，本次解码会少掉 340 和 380 毫秒两帧。对必须查找最后一次操作的系统，这会把旧状态错当成最终状态。

编解码库和编码参数不同，包的重排与尾部数量也可能变化。验收要检查读回的完整呈现时间序列，不要求所有设备都正好缓存两帧。这里的 `ms` 函数额外断言能整除成毫秒，仅适用于本测试数据。遇到每秒 30000/1001 帧等时间网格，应保留分数或统一到足够精确的刻度后再比较。

## 跳到关键帧仍然没有完成查找

传入 `stream` 时，`seek` 的目标以该流的时间基表示。实验从不晚于目标的关键帧附近开始，再向前解码。取到第一张晚于目标的帧才停止，并在候选中取最后一个不晚于目标的时刻。这里读到了 210 毫秒的帧，交给复盘模型的候选却仍是 80 毫秒。

如果容器的首个有效时间戳不从零开始，先定义业务时间零点。剪辑、拼接和流中断可能造成新的时间段。时间戳缺失或跳变的区间需要单独标记。在不连续片段上将所有整数一次排序，会把彼此无关的两个时钟周期拼在一起。

## 给选帧加一个拒绝条件

若旧画面可以无限延用，信号中断后一小时仍会返回最后一帧。这里为演示设定最大允许陈旧时间 90 毫秒，边界取等号。现场应根据目标对象的运动、画面更新方式与任务风险选择。程序输入是一段已经按呈现时间排序的同一媒体序列。

```python
from bisect import bisect_right

pts = [0, 40, 80, 210, 250, 340, 380]

def pick(t, limit):
    i = bisect_right(pts, t) - 1
    if i < 0 or t - pts[i] > limit:
        return None
    return pts[i]

for t in (-5, 120, 169, 170, 171, 210, 260, 500):
    guess = t // 40
    naive = pts[guess] if 0 <= guess < len(pts) else None
    print(t, naive, pick(t, 90))
assert pick(170, 90) == 80 and pick(171, 90) is None
```

```output
-5 None None
120 210 80
169 250 80
170 250 80
171 250 None
210 340 210
260 380 250
500 None None
```

第一列是目标毫秒，第二列按固定帧间隔拿编号，第三列按时间戳取候选。目标恰好落在 210 时，`bisect_right` 保留等于目标的新帧。170 时可以用 80，171 时却需要报告证据过期。整个区间内画面可能一直没刷新，也可能是采集通道已经中断。只靠 PTS 无法区分这两种原因。

{{fig:vfr-age|选择策略允许保留 90 毫秒。上一帧 80 毫秒，下一帧 210 毫秒。在 170 毫秒之后、210 毫秒之前，策略应显式报告无可用证据。}}

## 离线答对了，线上还缺哪一项

上面的索引可以事后检查全部画面，实时系统却不知道下一帧何时抵达。为每帧增加采集时刻、解码器交付时刻、视觉特征就绪时刻与使用它的请求编号。输出一个答案之前，分别核对它描述的画面没有越过事件边界，以及相关处理已经在回答截止前完成。媒体 PTS 本身无法证明接收端当时已经拿到这帧。

例如 80 毫秒的帧直到截止后才解码完成，即使离线回放总能找到它，也不能将它计作在线系统当时可用的证据。反过来，后续参考帧可能提前到达，仍然不应把其内容直接展示为过去发生的事。将这两条时间线对齐的方法见[音视频时钟]({{base}}/project/llm-inference/modality-clock/)。交给模型的如果是连续多帧而非一张图，还要检查[时间分组与视觉预算]({{base}}/project/llm-inference/vision-budget/)是否把后续画面合并进了同一个输入。
