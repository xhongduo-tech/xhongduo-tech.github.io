---
title: 语音帧标在 40 毫秒，什么时候才能真正算出
summary: 给未来的音频加一个脉冲，用短时傅里叶变换找出被改写的列。用两百种分包复核跨包窗口，再从头到尾复现一次带反射补边的离线特征。
points:
  - 区分帧时间、样本就绪与收包时刻
  - 维护重叠窗口和下一帧起点
  - 按训练时的约定恢复首尾特征
src: "[PyTorch 2.8 短时傅里叶变换](https://docs.pytorch.org/docs/2.8/generated/torch.stft.html) · [周期 Hann 窗](https://docs.pytorch.org/docs/2.8/generated/torch.hann_window.html) · [实输入单边频谱](https://docs.pytorch.org/docs/2.8/generated/torch.fft.rfft.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/resample-state, llm-inference/streaming-chunks, llm-inference/ctc-live, llm-inference/modality-clock]
tags: [语音推理, 短时傅里叶变换, STFT, 分包, 前视]
---

## 一个提前出现的字幕时间戳

语音服务声称每 10 毫秒就能输出一次新特征。看日志，第 4 列特征被标注为 40 毫秒，直到音频超过 50 毫秒才和离线版本一致。是不是前端慢了一个周期？

先在纸上画出这一列读取的样本。短时傅里叶变换把一段波形乘上一个窗函数，再把它分解到不同频率上。**相邻两列相隔多久、每一列使用多长波形、时间戳贴在哪个位置**，是三项独立的约定。即使计算瞬间完成，输入也要先收齐。把特征标签直接当作生成时刻，会把一部分必需的等待误记到模型头上。

## 在 45 毫秒处改动一个点

采样率 16 kHz，索引从 0 开始，音频已有前 640 点，覆盖 [0, 40) 毫秒。选择 320 点长的窗口，步长 160 点。使用 PyTorch 2.8 的 `torch.stft`，明确令傅里叶变换长度与窗口长度相等。

- `center=True` 时，第 4 列以第 640 点为中心，取区间 [480, 800)。要等右侧的 160 点。
- `center=False` 时，第 4 列从第 640 点开始，取 [640, 960)。若要用到 640 为止已经到达的最后一扇完整窗，应该读第 2 列的 [320, 640)。

{{fig:stft-frontier|时间轴用毫秒标记，竖线是目前已收到的右边界。第 720 点位于 45 毫秒，改变它会影响两扇与之相交的居中窗口。}}

在两条信号的前 40 毫秒保持完全一致，只改第二条信号在 45 毫秒处的一个点。用矩形窗让直流量直接反映窗口内样本之和。以下两个依赖 PyTorch 的程序都使用 Python 3.12.16、PyTorch 2.8.0 和 CPU。

```bash
python - <<'PY'
import torch

def spec(x, center):
    return torch.stft(x, n_fft=320, hop_length=160, win_length=320,
                      window=torch.ones(320), center=center,
                      pad_mode="reflect", return_complex=True)

a = torch.zeros(1600)
b = a.clone()
b[720] = 1.0
assert torch.equal(a[:640], b[:640])
for centered in [True, False]:
    x, y = spec(a, centered), spec(b, centered)
    changed = (x != y).any(dim=0).nonzero().flatten().tolist()
    print("居中", centered, "帧数", y.size(1), "变化列", changed)

now = spec(b[:640], True)
offline = spec(b, True)
left = spec(b, False)
print("第 4 列直流量", now[0, 4].real.item(), offline[0, 4].real.item())
print("对齐后吻合", torch.equal(offline[:, 1:-1], left))
assert torch.equal(now[:, 3], offline[:, 3])
assert not torch.equal(now[:, 4], offline[:, 4])
PY
```

```output
居中 True 帧数 11 变化列 [4, 5]
居中 False 帧数 9 变化列 [3, 4]
第 4 列直流量 0.0 1.0
对齐后吻合 True
```

把目前收到的 640 点当成完整文件，PyTorch 会按要求在边缘做反射填充。第 4 列可以提前产生，直流量却是零。后面的真实样本一旦到达，该列就变成 1。此刻输出的第 3 列已经只依赖真实可用样本，两个版本完全一致。

对这个例子，居中窗口丢掉首尾各一列后，剩余结果与左对齐完全相同。原因是半个窗长刚好等于一步。换成常见的 400 点窗、160 点步长，半窗是 200 点，已经无法用整数列的平移来复现同一组采样位置。直接翻转一个开关还可能改变模型看见的训练分布。

## 把步长从包大小里独立出来

接下来改为 400 点窗、步长 160，先不做首尾补边。假设第一包交出 200 点，第二包又交出 300 点。第一帧需要 400 点，实际拿到时已经到了位置 500。切出第一帧后，只能从缓冲区移走 160 点。后面 240 点是第一帧和第二帧的重叠部分，余下 100 点是下一帧额外拿到的输入。

{{fig:stft-packets|五个包合计 1000 个样本，任何单包都放不下一扇窗。连续保留重叠区能完整取出四帧。下方刻度区分理论就绪的位置与实际收到完整包的位置。}}

这个标准库实验直接用样本编号当内容，先验证取窗与分包的逻辑。输出记录窗口起点、理论上刚好收齐的右边界，以及消费整包时的实际位置。循环额外生成 200 种随机切分，比较每一帧的全部索引。

```python
import random

def frames(sizes, width=400, hop=160):
    assert 0 < hop <= width
    buf, out, received, offset = [], [], 0, 0
    for n in sizes:
        buf.extend(range(received, received + n))
        received += n
        while len(buf) >= width:
            out.append((offset, received, tuple(buf[:width])))
            del buf[:hop]
            offset += hop
        assert offset + len(buf) == received
    return out, len(buf)

chunks = [200, 300, 81, 250, 169]
rows, held = frames(chunks)
print("起点、理论就绪、到包位置", [(s, s+400, r) for s, r, _ in rows])
print("缓存", held, "逐包重置保留的帧", sum(len(frames([n])[0]) for n in chunks))
reference = [w for _, _, w in frames([1000])[0]]
rnd = random.Random(7)
for _ in range(200):
    cuts = [0] + sorted(rnd.sample(range(1, 1000), 12)) + [1000]
    sizes = [b-a for a, b in zip(cuts, cuts[1:])]
    assert [w for _, _, w in frames(sizes)[0]] == reference
print("200 组切分的窗口内容一致")
```

```output
起点、理论就绪、到包位置 [(0, 400, 500), (160, 560, 581), (320, 720, 831), (480, 880, 1000)]
缓存 360 逐包重置保留的帧 0
200 组切分的窗口内容一致
```

最后一帧在 880 点就具备完整输入，整包却要等到第 1000 点。额外的 120 点相当于 7.5 毫秒。这里假定网络传输和调度都不耗时，仅测按整包交付的影响。若包带有到达时间，还要单独记录从采集末点到实际处理的排队时间。

尾部仍有 360 点，其中 240 点已经进入过上一帧。如果结束时再把这 360 点的时长全部累加，会重复计算已经出现过的部分。要不要生成一个不完整窗口，应由模型边界契约决定。演示代码为了让索引看得清楚，用列表删除前缀，连续大流量下可改用固定大小的环形缓冲区和读写游标。

## 复现离线居中版本，首尾分别只处理一次

假设模型以居中、左右各 200 点反射补边的输入训练。可以先等前 201 个样本到达，用下标 200 到 1 构造左边，避免把起点本身重复一次。之后保持原来的窗长和步长，每次只在依赖完整时发布。最后收到明确的流结束信号，才把倒数第二个样本向前的 200 点逆序接到右侧。

下例把第一包改到 201 点，以便建立左边界。使用周期 Hann 窗和实数输入的单边傅里叶变换，比较整个复数频谱，避免只比较功率后漏掉相位错误。末尾只需要保留最后 201 点用于反射，示例从完整数组提取，便于和参考路径共用输入。

```bash
python - <<'PY'
import torch
from torch.nn.functional import pad

x = torch.arange(1000, dtype=torch.float64) % 29
w = torch.hann_window(400, dtype=torch.float64, periodic=True)
ref = torch.stft(x, 400, 160, 400, w, center=True,
                 pad_mode="reflect", return_complex=True)
buf = pad(x[:201][None, None], (200, 0), mode="reflect").flatten()[:200]
cols = []

def consume(part):
    global buf
    buf = torch.cat([buf, part])
    while buf.numel() >= 400:
        cols.append(torch.fft.rfft(buf[:400]*w))
        buf = buf[160:]

for block in x.split([201, 299, 81, 250, 169]):
    consume(block)
    print(len(cols), end=" ")
print("结束前")
consume(x[-201:-1].flip(0))
got = torch.stack(cols, dim=1)
print("结束后", len(cols), "与整段一致", torch.allclose(ref, got, rtol=0, atol=1e-8))
assert torch.allclose(ref, got, rtol=0, atol=1e-8)
PY
```

```output
1 2 3 4 6 结束前
结束后 7 与整段一致 True
```

第五包交出后，已经有六列。最后一列中心为 960，右侧本来应延伸到 1160。只有在流确实结束时，才知道这 160 点只能用边界规则补出。把一次暂时的网络停顿当作结束，会让这一列提前定稿，而且后续重新开始时又会多造一个左边界。

这份实现限定信号长度至少 201 点，短于该长度时要专门定义拒绝、等待或其他填充策略。改变窗函数、奇偶长度、频谱归一化、补边方式，或者让窗长小于傅里叶变换长度，都要重新推导位置。PyTorch 在后一种情况下会先把窗口两侧补到变换长度，不能直接套用上面的 200 点结论。

## 怎样给上线报告分账

先用[同一份连续重采样结果]({{base}}/project/llm-inference/resample-state/)作为输入，整段与随机分包逐列比较。分别报告首帧、内部帧和末帧的最大误差，标记每列是否依赖补边。然后把每列的媒体时间、最后一个必需样本、整包到达、特征完成和识别提交分开记。这样能分辨等待发生在模型前端、收包策略还是后续解码。

如果产品选择提前展示暂定结果，保留当时已知的输入边界，统计后续到达造成的修订。离线频谱完全一致只能证明前端契约成立，不能替代对字幕延迟、稳定性和最终准确率的验收。
