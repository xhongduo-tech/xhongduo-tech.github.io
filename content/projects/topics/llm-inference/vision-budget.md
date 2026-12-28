---
title: 六帧一次送入刚好能放下，分两段后为什么超出上下文
summary: 用 Transformers 的视频预处理器实测五组网格，复核分辨率取整、奇数帧补齐和空间合并。对同一批画面改动切分位置，检查实际需要的视觉位置、文本空间和时间边界。
points:
  - 测量视觉塔入口与语言模型位置数
  - 定位奇数分段引起的预算跳变
  - 联合验收文本余量和证据时序
src: "[Transformers 4.57.3 的视频预处理器](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/video_processing_qwen2_vl.py) · [尺寸选择与缩放](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py) · [Qwen2.5-VL 的媒体位置展开](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/video-pts, llm-inference/modality-clock, llm-inference/lora-multimodal, llm-inference/media-cache]
tags: [多模态, 动态分辨率, 视觉词元, Qwen2.5-VL, 分块]
---

## 入口看的是帧数，后端接的是网格

服务的请求上限设为六帧。一次送入六帧可以返回，把它们拆成两个三帧片段后，却被同一个上下文预算拒绝。输入的像素总数完全相同，模型与文字要求也没有变化。问题出在「每个片段单独预处理」这一步。

以下使用 Transformers 4.57.3 的 `Qwen2VLVideoProcessor`，对照同版本 Qwen2.5-VL 处理器展开视频位置的逻辑。明确指定空间块边长 14、时间块长 2、空间合并边长 2。输入为已经选好的 RGB 帧，不再二次采样。参数是这个实验的约定，不能据此推断其他模型或其他服务版本的视觉位置计算方式。

处理时先将高度与宽度调整为 28 的倍数，兼顾像素上下限。相邻两帧组成一组，每组内按 14 × 14 划分空间。若输入有奇数帧，最后一帧在这个配置下会被重复一次。随后每组相邻的 2 × 2 个空间块在送入语言模型前合并。

{{fig:vision-patches|从相邻两帧各取一个 28 × 28 的区域。每个时间块含两帧，空间上切成四个 14 × 14 的小块，合并后占一个语言模型视觉位置。}}

于是有两套需要区分的数量。预处理输出的网格记为 $(T,H,W)$，其中 $T$ 已经是按两帧分组后的时间数，$H$ 和 $W$ 是按 14 个像素切出的空间块数。

$$N_{\text{patch}}=THW,\qquad N_{\text{visual}}=\frac{THW}{2^2}$$

把 `grid_thw` 的第一个数再除一次 2，会把时间分组重复计算。反过来，若直接拿扁平化的行数作为语言模型位置，就漏掉空间合并。这两个错误对预算的影响方向正好相反。

## 先让真正的处理器给出形状

本机在 Python 3.12.16、PyTorch 2.8.0、torchvision 0.23.0、Transformers 4.57.3 中运行。程序直接创建处理器，只用合成的 CPU 张量，不下载模型权重、不连接推理服务。测试限制每帧调整后的像素预算，最小为 $4\times28^2$，最大为 $256\times28^2$。显式提供尺寸字典，避免继承其他配置的默认阈值。

```bash
python - <<'PY'
import torch
from transformers import Qwen2VLVideoProcessor

processor = Qwen2VLVideoProcessor(
    size={"shortest_edge": 4 * 28**2, "longest_edge": 256 * 28**2},
    patch_size=14, temporal_patch_size=2, merge_size=2,
)
for n, h, w in [(4, 320, 573), (4, 320, 575), (5, 320, 575),
                (6, 320, 575), (6, 720, 1280)]:
    frames = torch.zeros((n, 3, h, w), dtype=torch.uint8)
    batch = processor(videos=[frames], do_sample_frames=False, return_tensors="pt")
    t, gh, gw = batch.video_grid_thw[0].tolist()
    features = batch.pixel_values_videos
    tokens = t * gh * gw // processor.merge_size**2
    print((n, h, w), (t, gh, gw), tuple(features.shape), tokens)
    assert tuple(features.shape) == (t * gh * gw, 3 * 2 * 14**2)
    assert t == (n + 1) // 2
PY
```

```output
(4, 320, 573) (2, 22, 40) (1760, 1176) 440
(4, 320, 575) (2, 22, 42) (1848, 1176) 462
(5, 320, 575) (3, 22, 42) (2772, 1176) 693
(6, 320, 575) (3, 22, 42) (2772, 1176) 693
(6, 720, 1280) (3, 24, 42) (3024, 1176) 756
```

输出从左到右是原始帧数与高宽、处理后的三维网格、送给视觉编码器的数组形状，以及按合并规则算出的语言模型位置数。每一行宽度 1176，来自 $3\times2\times14\times14$ 个数值。它描述一个尚未投影的图像块，和语言模型的隐藏维度无关。

观察前两行。原始宽度从 573 增至 575，只多两个像素，按 28 对齐时跨过取整边界，处理宽度从 560 跳到 588。相同高度 320 取到 308。四帧分两组，位置数从 $2\times11\times20=440$ 跳到 $2\times11\times21=462$。如果按原始像素比例估算这次增量，很难预测这 22 个位置。

最后一行的原图尺寸远超预算，处理器根据面积约束缩放并重新对齐，得到的网格为 24 × 42。还原后的每帧为 336 × 588 像素。实际每组占 252 个位置，没有恰好用满 256 个。不要把像素上限当成输出位置的精确值。

## 分段让同样的六帧多出一组

固定高度 320、宽度 575。在这组参数下，每两个连续帧对应 231 个视觉位置。把原始六帧编号为 0 到 5。

- 一次处理，分组是 `(0,1) (2,3) (4,5)`，共三组。
- 拆成三加三，两个片段各自补齐，变成 `(0,1) (2,2)` 与 `(3,4) (5,5)`，共四组。
- 拆成四加二，仍是三组。输入拆成两段后，位置编码、分隔标记和可见上下文仍可能变化，不能只凭数量相同就宣称模型等价。

{{fig:vision-split|同一串六帧在不同边界上切开。浅色重复项来自片段内部补齐，额外一组需要 231 个视觉位置。}}

以下容量检查假设所有片段都进入**同一个请求**，可用上下文总长 2048。文字和控制标记统一先按 960 个位置记账，留 320 个位置生成输出。固定文字项是为了只观察视觉切分的影响。程序读取上一步实测的空间网格，分别对每段时间长度向上取整。

```python
from math import prod

def plan(frames, widths, text, reserve, limit):
    # 用于本例的实测网格，所有输入高 320 像素，未改变采样帧数
    hw = {573: (22, 40), 575: (22, 42)}
    grid = [((n + 1) // 2, *hw[w]) for n, w in zip(frames, widths, strict=True)]
    patches = sum(map(prod, grid))
    assert all(h % 2 == w % 2 == 0 for _, h, w in grid)
    required = text + reserve + patches // 4
    return patches, patches // 4, required, limit - required

for (n, widths) in [([6], [575]), ([3, 3], [575, 575]), ([4, 2], [575, 575]),
                     ([4], [573]), ([4], [575])]:
    print(n, widths, plan(n, widths, 960, 320, 2048))
```

```output
[6] [575] (2772, 693, 1973, 75)
[3, 3] [575, 575] (3696, 924, 2204, -156)
[4, 2] [575, 575] (2772, 693, 1973, 75)
[4] [573] (1760, 440, 1720, 328)
[4] [575] (1848, 462, 1742, 306)
```

后四个数分别是视觉编码前的块数、语言模型的视觉位置、计划占用和剩余位置。三加三一行从剩余 75 变为超出 156，差额正好是额外的一组。若实际模板为每个片段添加了新的边界词元，应再将差额计入。若两段分别发往互相独立的请求，则要逐请求计算峰值，并另算两次调用的总成本。

## 实时服务应该攒一帧，还是补一帧

第三行五帧和第四行六帧的视觉位置数相同。前者最后一组读到第五帧两次，后者读到第五和第六帧。若用户在第五帧后立刻要求解释当前状态，等待下一帧能提供新信息，却可能越过任务的证据截止点。若只为节省预算便把第五帧与未来画面合并，答案会泄漏后续事件。

持续流可暂存一个尚未配对的尾帧，等待下一次提交时先与新帧组合。结束信号抵达且模型允许时，再按单段规则补末帧。代价是额外等待，且这个做法要求服务能保持连续的时序语义。若旧段已经推理并写入缓存，下一次补到真实第六帧后，最后一个输入组已经改变，不能沿用旧组的视觉特征。

## 把测量落到真正的入口

对每次请求，至少记录解码后实际选中的帧时间、分段列表、调整后尺寸、返回的 `video_grid_thw`、完整模板展开后的输入长度和生成保留量。若直接读取了完整 `input_ids`，其中已展开的视觉位置不要再加一次。批量填充后，要区分实际有效长度和分配给整个批次的张量宽度。

服务验收放入三对输入。用 573 与 575 像素检查空间取整，用五帧与六帧检查时间补齐，用六与三加三检查分段。先比较处理器结果和服务端记录，再比较模型是否读取了正确的时段。若网格一致而内容像上一帧，继续检查[媒体缓存身份]({{base}}/project/llm-inference/media-cache/)。若记录里的画面已经来自未来，则回到[按时间戳选帧]({{base}}/project/llm-inference/video-pts/)。
