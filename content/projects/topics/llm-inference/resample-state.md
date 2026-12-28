---
title: 每包都转成 16 kHz，拼接后为什么仍会漂移
summary: 用 44.1 kHz 到 16 kHz 的转换拆开三个问题。先追踪整数采样点的余数，再用 PyAV 测量滤波器尾部，最后构造长度完全一致、波形却已改变的反例。
points:
  - 推导采样计数的累积误差
  - 对照整段、连续分块和重建转换器
  - 把丢包、重连与正常结束分开处理
src: "[FFmpeg libswresample 缓冲、延迟与排空](https://ffmpeg.org/doxygen/trunk/group__lswr.html) · [PyAV 16.0.1 的 AudioResampler 实现](https://github.com/PyAV-Org/PyAV/blob/v16.0.1/av/audio/resampler.py) · [PyAV 音频帧与队列](https://pyav.org/docs/stable/api/audio.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/modality-clock, llm-inference/stft-causality, llm-inference/streaming-chunks, inference-deployment/audio-resume]
tags: [语音推理, 重采样, 时间戳, FFmpeg, PyAV]
---

## 两个不同的「少了几毫秒」

前端把麦克风输入切成小包，识别器只收 16 kHz 单声道样本。离线读完整段音频一切正常，切到在线服务后，字幕与画面越来越不同步。另一个客户端没有明显漂移，却在每个包的接缝附近留下周期性的扰动。

先在模型之前分开量三个数字。按媒体时间，这段输入应该覆盖多少输出采样点？转换器此刻真正交出了多少？把各包输出拼起来，与整段转换的每个位置能否对上？第一项是计数，第二项包含缓冲，第三项检验跨包的滤波状态。它们可以独立出错。

## 为什么固定大小的包不一定给出固定的点数

用一个可以手算的时钟模型。采样率从 44100 变为 16000，比例约分后为 160/441。连续 1000 个源采样点覆盖约 362.812 个目标采样间隔。每包都向下取整成 362 个，未满一个点的时间就被反复丢弃。

本文采用从零开始、按累计输入长度向下取整的**账面计数**。第一个包到达时，把 1000 乘 16000 除以 44100，得到商 362 和余数 35800。下一个包到达时把这个余数加回分子，可以得到 363 个点。任何一步都只需要保存一个整数余数，避免反复把浮点秒数转成毫秒再转回样本。

{{fig:resample-debt|前八个 1000 点输入包的目标点数。上排独立截断，下排传递余数。右侧累计差在第八包已达到六个采样点。}}

```python
def counts(chunks, src=44100, dst=16000):
    remainder = total = 0
    sizes = []
    for samples in chunks:
        out, remainder = divmod(remainder + samples * dst, src)
        total += out
        sizes.append(out)
    assert (total, remainder) == divmod(sum(chunks) * dst, src)
    return total, remainder, sizes[:8]

for blocks in ([44100], [1000]*44 + [100], [441]*100):
    print("分块数", len(blocks), counts(blocks))
    print("逐块向下取整", sum(n*16000 // 44100 for n in blocks))
```

```output
分块数 1 (16000, 0, [16000])
逐块向下取整 16000
分块数 45 (16000, 0, [362, 363, 363, 363, 363, 362, 363, 363])
逐块向下取整 15964
分块数 100 (16000, 0, [160, 160, 160, 160, 160, 160, 160, 160])
逐块向下取整 16000
```

一秒拆成 44 个整包和一个 100 点尾包，逐包取整只剩 15964 个点，短了 2.25 毫秒。若每秒都严格重复这种分包，在没有其他纠正机制时，一分钟会累积 135 毫秒。最后一组每包正好 441 点，单包转换整除，两个数字重新对齐。

这个程序可作为时钟核对器。它没生成任何重采样波形，也没有模拟滤波器的起止处理。真实库可能按另一种端点约定决定输出长度，尤其是在任意数量的输入点结束时。验收真实转换器时，要用相同库、相同配置和相同边界策略跑整段作为参考。

## 一个有记忆的转换器

降采样需要抑制会折叠到新频带的成分。生成某个输出样本时，滤波器通常会利用相邻的多个输入点，其中可能包括还没到达的后续点。一个输入包刚交进去，输出不必立刻覆盖到同一时刻。FFmpeg 的 libswresample 文档提供 `swr_get_delay` 查询当前延迟，也给出了结束时以空输入取回缓冲输出的做法。

这为在线程序带来两个约束。连续媒体段内要让同一个转换器看见前后相邻的声音，不能在每次网络回调后把它当作整段结束。真正结束时则要取完仍在内部等待的输出，再关闭下游的特征窗口。否则前者会引入大量人为边界，后者会丢掉真正的尾部。

{{fig:resample-flush|本机一秒测试信号的输出。保持状态时到最后一个包已取回 15984 点，正常结束再交出 16 点。每包重建转换器时总长度取决于分包方式。}}

## 把同一秒信号换三种喂法

下列测试使用 Python 3.12.16、PyAV 16.0.1、NumPy 2.3.5 和随本机发行包装载的 libswresample 6.1.100，在内存中生成单频测试信号，无需真实录音。输出 `fltp` 为分平面的单精度浮点，单声道只取第一个平面。每帧的展示时间戳按源采样点计，时间基为 1/44100 秒。

整段模式一次送入。连续模式分 45 次送入，只在最后调用一次 `resample(None)`。错误对照把每一包都视为从零开始的新录音，每包都单独建立和排空转换器。函数收集每次返回的全部帧，即使一次调用返回的数量并不固定。

```bash
python - <<'PY'
from fractions import Fraction
import av
import numpy as np

src, dst = 44100, 16000
x = np.sin(2*np.pi*997*np.arange(src)/src).astype("float32")

def convert(parts):
    r = av.AudioResampler(format="fltp", layout="mono", rate=dst)
    output = []
    for start, a in parts:
        frame = av.AudioFrame.from_ndarray(a[None, :], format="fltp", layout="mono")
        frame.sample_rate = src
        frame.time_base = Fraction(1, src)
        frame.pts = start
        output.extend(r.resample(frame))
    pending = r.resample(None)
    y = np.concatenate([f.to_ndarray()[0] for f in output + pending])
    return y, sum(f.samples for f in pending)

chunks = [(i, x[i:i+1000]) for i in range(0, src, 1000)]
whole, tail = convert([(0, x)])
live, delay = convert(chunks)
reset = np.concatenate([convert([(0, a)])[0] for _, a in chunks])
print("整段、分块、逐块重建", len(whole), len(live), len(reset))
print("排空前、尾部", len(live) - delay, delay)
print("逐块与整段相同", np.allclose(whole, live, atol=1e-6, rtol=0))
print("重建后前 16000 点吻合", np.allclose(reset[:dst], whole, atol=1e-6, rtol=0))
assert len(whole) == len(live) == dst
assert np.allclose(whole, live, atol=1e-6, rtol=0)
fixed = np.concatenate([convert([(0, x[i:i+441])])[0] for i in range(0, src, 441)])
print("等长重建", len(fixed), np.allclose(whole, fixed, atol=1e-6, rtol=0))
assert len(fixed) == dst and not np.allclose(fixed, whole, atol=1e-6, rtol=0)
diff = np.abs(fixed - whole).reshape(100, 160)
print("边界误差更大", bool(diff[:, :16].mean() > diff[:, 64:96].mean()))
print("库版本", av.__version__, av.library_versions["libswresample"])
PY
```

```output
整段、分块、逐块重建 16000 16000 16008
排空前、尾部 15984 16
逐块与整段相同 True
重建后前 16000 点吻合 False
等长重建 16000 False
边界误差更大 True
库版本 16.0.1 (6, 1, 100)
```

连续模式还差 16 点时，如果马上认定有数据丢失，再主动补 16 个零，就会和转换器真正交出的尾部发生重复。这次尾部相当于 1 毫秒，仅描述这一配置下流结束时仍需取回的数据量。它无法代表内部每一帧的固定延迟。

独立重建的 45 包反而多出来 8 点。取前 16000 点硬截断，结果仍然不同。再把分包调到每包恰好 441 点，让点数完全整除，长度虽然一致，波形比较仍失败。程序把每组的前 16 点与中间 32 点分别取平均绝对误差，前者更大。这次误差与接缝有关，仅用每秒采样点总数将无法发现它。

## 线上把分歧缩小到一次交接

对同一条测试流，保存源起始位置、实际收到的源点数、每次交出的输出点数和正常结束排出的尾部。另记一次媒体段标识。用几组随机分包反复回放，均与同一份整段结果比较。

| 观测 | 接着验证 |
| --- | --- |
| 收到的源起点与上包末点不同 | 检查重发、乱序和缺口，先恢复真实输入次序 |
| 流中数量暂时落后，排空后恢复一致 | 核对转换器缓冲，检查下游是否过早关闭 |
| 长度一致，误差集中在各包边缘 | 检查是否逐包重置状态、补零或重复做边界延拓 |
| 波形与连续基准相同，字幕仍向后漂 | 对照输出采样时钟、[特征取窗]({{base}}/project/llm-inference/stft-causality/)与显示时间，分离计算排队 |

输入真的发生中断时，系统必须明确选择保留空档、填充已标记的静音，或开始新媒体段。跳过缺失区间后直接把两侧拼接，会让时间轴缩短。按真实物理时长补齐又可能改变识别器的断句行为。无论选哪一种，都应让识别、字幕和回放使用同一规则。

最后，两个独立设备的实际采样时钟可能长期有偏差。即便这份整数账本与滤波器逐点对上，也只能证明给定输入的处理一致。要定位设备间的时钟漂移，还要对照稳定的外部时间参考，保留各端的采样计数和时间戳，不能用一次尾部补点把长期偏差藏掉。
