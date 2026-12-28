---
title: 镜头已经更新，模型为什么还在描述上一帧
summary: 对照五帧补齐与六帧真实输入的预处理结果，在相同网格里找出发生变化的那一组。再回放六个请求，分别检验媒体身份、变换配置与语言前缀。
points:
  - 实测同形输入的内容差异
  - 为不同缓存层选择依赖条件
  - 用冷启动对照和更新次序验收
src: "[vLLM v0.35.0 的多模态输入与缓存](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/multimodal_inputs.md) · [多模态标识的信任边界](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/security.md) · [vLLM 前缀缓存设计](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/) · [Transformers 4.57.3 视频预处理源码](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/video_processing_qwen2_vl.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/vision-budget, llm-inference/video-pts, llm-inference/prefix-caching, llm-inference/cache-routing]
tags: [多模态, 视频缓存, 视觉编码器, 前缀复用, vLLM]
---

## 更新后的路径没有变

一个直播间固定使用一个地址提供最新画面。第一轮，画面里只有一辆车。第二轮，另一辆车从右侧出现，但模型回答仍然和第一轮完全相同。负责视觉服务的人检查了新图的宽高、视频帧数上限和模板长度，三项都没有变化。

这些检查只能说明输入的形状可以兼容。还要确认请求实际携带了哪一版媒体，预处理缓存返回了什么，视觉编码器是否重算，最后把哪段状态交给语言模型。先用一个能精确比较的输入构造反例，避免把生成结果的随机性带进排查。

## 同样多的视觉位置，最后一组已经改变

在[视觉位置预算]({{base}}/project/llm-inference/vision-budget/)里，每两个相邻帧构成一个时间组，末尾只有一帧时重复补一帧。假设流的前五个真实画面已经到达，最后一组为第五帧与它自己的副本。第六帧到达以后，最后一组要改为第五、第六帧。两次调用的时间组数都是三，空间尺寸也完全相同。

{{fig:media-tail|每个小格代表一份有版本的画面。前两组没有改动，最后一组从第五帧重复两次变为两个不同输入。右侧是实际发生变化的块数。}}

以下在本机 CPU 上运行 Transformers 4.57.3、PyTorch 2.8.0、torchvision 0.23.0 和 Python 3.12.16。用两种亮度区分第五、第六帧。显式保留每一帧，直接比较交给视觉塔的预处理张量。这里没有执行神经网络前向。

```bash
python - <<'PY'
import torch
from transformers import Qwen2VLVideoProcessor

p = Qwen2VLVideoProcessor(
    size={"shortest_edge": 4 * 28**2, "longest_edge": 256 * 28**2},
    temporal_patch_size=2, patch_size=14, merge_size=2,
)
x = torch.zeros((6, 3, 112, 112), dtype=torch.uint8)
x[4].fill_(40)
x[5].fill_(180)

def process(video):
    out = p(videos=[video], do_sample_frames=False, return_tensors="pt")
    t, h, w = out.video_grid_thw[0].tolist()
    return out.pixel_values_videos.view(t, h*w, -1)

a, b = process(x[:5]), process(x)
changes = (a != b).any(dim=2).sum(dim=1).tolist()
print(tuple(a.shape), tuple(b.shape))
print("每个时间组发生变化的块数", changes)
assert changes == [0, 0, 64]
c = process(x[[0, 1, 2, 3, 5, 4]])
assert not torch.equal(b, c)
print("最后两帧互换是否改变结果", not torch.equal(b, c))
PY
```

```output
(3, 64, 1176) (3, 64, 1176)
每个时间组发生变化的块数 [0, 0, 64]
最后两帧互换是否改变结果 True
```

每个时间组有 8 × 8 个空间块，每块由 1176 个数值描述。最后一组的 64 块都变了。把最后两帧调换顺序，输入仍然改变。若缓存键只包含帧集合、组数和分辨率，三种不同输入就有可能被错误地当成同一份特征。

反过来，前两组预处理结果相等，也不能据此跳过所有视觉层。若编码器的注意力或归一化会读取其他时间组，新帧可能改变前面各组的最终表示。要在中间层复用，先核实这层允许依赖的输入范围，再与完整重算逐层比较。仅从这个程序可以确认的是特定预处理输出的变化范围。

## 每一层分别缓存什么

假设一个输入由图像、问题文字和模型提示组成。下面是自行设计缓存时应核对的依赖，具体实现可能还包含其他字段。

| 准备复用的结果 | 影响结果的输入 | 一个必须检查的变化 |
| --- | --- | --- |
| 已解码的画面 | 不可变的媒体版本、帧位置、解码和方向策略 | 地址固定，文件内容被替换 |
| 视觉预处理张量 | 有序画面与重复项、缩放裁剪、采样与归一化配置 | 整图改成中心裁剪 |
| 编码特征 | 处理器输出、视觉塔和投影层版本、相关适配器、时空上下文 | 某层能读取同组之外的新帧 |
| 语言模型的前缀状态 | 前缀顺序、文字与位置、媒体及其嵌入、相关模型配置 | 相同图片之前的文字改变 |

这里特别要看文字与图片的**相对位置**。若问题在图像之后，改动问题不一定影响前面已经完成的视觉前缀。若问题在之前，普通因果语言模型处理到图像位置时已看过不同文字，即便使用了完全相同的视觉特征，后续的语言模型状态也可能不同。

{{fig:media-prefix|输入依赖按从左到右排列。上半部分前缀文字改变，视觉处理可独立命中，语言前缀却要重新核验。下半部分只有图片之后的问题改变。}}

## 哪一种命中值得保留

给一个教学用的缓存做六次请求回放。要保存的是**包含前置文字的完整输入段**的结果。测试中媒体已经用有序帧版本表示，模型与运行配置固定。把独立重算所使用的输入当作校验标签，每次有命中就比较标签。这里检验的是声明的输入契约，不模拟 vLLM 内部结构，也不假定不同输入的最终答案一定不同。

```python
rows = [
    # 同一直播流。三列是有序帧版本、预处理配置、问题前缀
    ((5, 5), "原图", "左边"),
    ((5, 6), "原图", "左边"),
    ((6, 5), "原图", "左边"),
    ((6, 5), "中心裁剪", "左边"),
    ((6, 5), "中心裁剪", "右边"),
    ((6, 5), "中心裁剪", "右边"),
]
def replay(identity):
    cache = {}
    hits, wrong = [], []
    for i, (frames, transform, prefix) in enumerate(rows):
        key = identity(frames, transform, prefix)
        if key in cache:
            hits.append(i)
        # 把独立重算所依赖的输入作为测试标签
        reference = (frames, transform, prefix)
        got = cache.setdefault(key, reference)
        if got != reference:
            wrong.append(i)
    print("命中", hits, "不匹配", wrong)

replay(lambda f, t, p: "直播间 1")
replay(lambda f, t, p: (tuple(sorted(f)), t, p))
replay(lambda f, t, p: (f, t))
replay(lambda f, t, p: (f, t, p))
```

```output
命中 [1, 2, 3, 4, 5] 不匹配 [1, 2, 3, 4, 5]
命中 [2, 5] 不匹配 [2]
命中 [4, 5] 不匹配 [4, 5]
命中 [5] 不匹配 []
```

第一行把整个直播间都当成一个对象，五次命中全部不匹配。第二行虽然记住了画面编号，却先做排序，第 2 号请求把 `(6,5)` 错看成 `(5,6)`。第三行去掉文字依赖，第 4、5 号都取得了第 3 号的旧记录。第 5 号已经与前一次请求完全一样，为什么仍然错？因为第 4 号是一次错误命中，缓存根本没有更新。污染会延续到后续请求。

最后一种规则只在第 5 号命中，回放中没有用错对象。若目标改为与文字无关的纯视觉预处理，第三种规则反而有机会省去一次合法的重算。判断是否命中正确之前，先在报告里写清楚究竟在复用哪一层。

## 接入 vLLM 时，谁能给媒体命名

vLLM v0.35.0 的多模态输入指南允许调用方通过 `multi_modal_uuids` 为各媒体项提供稳定标识。文档明确提示，调用方提供的标识不会被引擎拿去与实时媒体内容做一致性比对。其余缓存条件相同、旧记录仍在时，重复使用标识可能沿用处理或编码结果。固定地址背后的内容可变，就不能仅用该地址代表一个版本。

优先让服务按实际输入处理缓存身份。若上游确实需要提供稳定标识，应由可信的媒体管理方为不可变版本分配，覆盖片段选择与变换的实际依赖，按权限边界控制复用范围。不要让不受信任的外部请求直接指定共享身份。附着版本号的前提是内容改变时版本号一定变化，只有一个不断被覆盖的「当前版本」字段仍然不够。

## 线上复核用交替回放

准备同一地址的两版已知测试画面 A 与 B。先绕开复用，在独立环境获取两者的解码结果、预处理数组与必要的中间表示。然后按 A、A、B、A、B 的顺序交替提交，保存每次请求实际取得的媒体版本、变换配置、命中层和输出。让第二个 A 成为正对照，让第一次 B 暴露旧缓存错误。

若冷启动也拿到 A，先检查媒体获取与选帧。若解码为 B、预处理仍为 A，优先缩小到预处理层。若预处理正确而编码特征错误，检查视觉版本和时序依赖。各中间结果都正确时，再检查语言前缀、模板顺序与输出复用。最后才比较节省的编码时间与显存。即使文字答案表面一致，也必须保留中间证据，避免一次恰巧相同的回答掩盖错误复用。
