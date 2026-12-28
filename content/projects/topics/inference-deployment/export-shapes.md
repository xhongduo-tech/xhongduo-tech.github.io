---
title: 动态长度的 ONNX 模型能运行，为什么第五帧就算错
summary: 从最后四帧求均值的小模型开始，对照两条实际导出路径。重现动态输入轴仍保留错误分支，再找出导出程序和推理运行时接受的长度范围差异。
points:
  - 用最小越界输入暴露跟踪时固化的控制流
  - 读取导出程序实际保留的范围约束
  - 对全部合法长度及三组非法形状分别验收
src: "[PyTorch 2.8 的 ONNX 导出参数](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/onnx/__init__.py) · [导出捕获与形状修正](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/onnx/_internal/exporter/_capture_strategies.py) · [torch.export 范围约束](https://docs.pytorch.org/docs/2.8/export.html) · [ONNX 结构检查](https://onnx.ai/onnx/api/checker.html) · [ONNX Runtime 推理](https://onnxruntime.ai/docs/api/python/api_summary.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/model-prep, inference-deployment/acceptance, llm-inference/streaming-chunks, llm-inference/video-pts]
tags: [ONNX, 动态形状, 部署验收, PyTorch, 时序模型]
---

## 一个只需要五个数字的失败样本

流式模型每次提交一段帧级特征，取最后四帧的平均值。片段还不到四帧时使用全部已有帧。模型导出后，长度三与长度四的测试全部通过，输入元数据也写着动态时间轴。现在把输入从 [1, 2, 3, 4] 延长到 [1, 2, 3, 4, 5]。参考结果从 2.5 变为 3.5，部署端只变为 3。

这个差值已经提示了调查方向。五个数的平均值正好是 3，说明第一个本应被移出窗口的值可能还在参与计算。用全零或所有帧都相同的输入，即使窗口完全错误也看不出差异。

{{fig:export-window|前四帧时两条路径选中同一组元素。第五帧是第一个可以区分「始终全局平均」和「最多看四帧」的样本。}}

## 显式选择旧的跟踪路径

本机运行 Python 3.12.16、PyTorch 2.8.0、ONNX 1.19.1、ONNX Runtime 1.23.2 和 NumPy 2.3.5。后两段另用 onnxscript 0.5.7 与 onnx-ir 0.1.12。模型由代码构造，ASGI、摄像头和 GPU 都不参与。批大小固定为一，时间轴是唯一动态维度。

第一段显式选用 `dynamo=False`、opset 17 和 dynamic_axes，便于复现旧服务里的跟踪行为。每次导出都执行 ONNX 完整结构检查、读取输入形状、查找 Slice 算子，并用 CPUExecutionProvider 运行。第一列 fixed 为 False 时根据输入长度决定是否切片，为 True 时无条件取末尾四项。

```bash
python - <<'PY'
from io import BytesIO
import warnings
import torch
import onnx
import onnxruntime as ort

class Pool(torch.nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
    def forward(self, x):
        if self.fixed or x.shape[1] > 4:
            x = x[:, -4:]
        return x.mean(dim=1)

def trial(fixed, sample):
    m = Pool(fixed).eval()
    f = BytesIO()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        torch.onnx.export(m, (torch.zeros(1,sample),), f, dynamo=False,
                          input_names=["x"], output_names=["y"], opset_version=17,
                          dynamic_axes={"x":{1:"time"}})
    warned = any(issubclass(w.category, torch.jit.TracerWarning) for w in seen)
    raw = f.getvalue()
    g = onnx.load_model_from_string(raw)
    onnx.checker.check_model(g, full_check=True)
    session = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    print(fixed, sample, "警告", warned, session.get_inputs()[0].shape,
          "有切片", any(n.op_type=="Slice" for n in g.graph.node))
    for n in [1,3,4,5,8]:
        x = torch.arange(1, n+1, dtype=torch.float32).reshape(1,n)
        y = session.run(None, {"x":x.numpy()})[0]
        print(n, m(x).item(), y.item())

for pair in [(False,3), (False,8), (True,3)]:
    trial(*pair)
PY
```

```output
False 3 警告 True [1, 'time'] 有切片 False
1 1.0 1.0
3 2.0 2.0
4 2.5 2.5
5 3.5 3.0
8 6.5 4.5
False 8 警告 True [1, 'time'] 有切片 True
1 1.0 1.0
3 2.0 2.0
4 2.5 2.5
5 3.5 3.5
8 6.5 6.5
True 3 警告 False [1, 'time'] 有切片 True
1 1.0 1.0
3 2.0 2.0
4 2.5 2.5
5 3.5 3.5
8 6.5 6.5
```

用长度三导出时，Python 判断选择了不切片的路径。导出的图接受长度五和八，却只有当时记录下来的求均值路径。长度八时，参考选出 5、6、7、8，均值 6.5，部署端得到全段均值 4.5。结构检查可以验证模型内部的一致性，无法知道产品要求的窗口究竟是多少。

改用长度八导出，Python 判断走到切片分支，仍有跟踪警告，五个样例却都通过。原因在于这里的负索引切片对短输入恰好等价于取全部。第三组把这种等价直接写进模型，去掉依赖输入长度的 Python 条件。换成长短序列使用不同网络的业务规则，就不能用这个简化。

## 导出时要求 1 到 128，实际留下什么范围

再换到 `dynamo=True` 路径，关闭退回旧路径的选项，改用 dynamic_shapes 和 opset 18。仍然直接取最后四帧。这次同时检查三件事。普通 PyTorch 如何计算，导出的 ExportedProgram 模块是否接受输入，以及转换得到的 ONNX 模型在运行时给出什么结果。

```bash
python - <<'PY'
import torch
import onnx
import onnxruntime as ort

class Pool(torch.nn.Module):
    def forward(self, x):
        return x[:, -4:].mean(dim=1)

m = Pool().eval()
time = torch.export.Dim("time", min=1, max=128)
graph = torch.onnx.export(m, (torch.zeros(1,8),), dynamo=True, fallback=False,
                          dynamic_shapes={"x":{1:time}}, input_names=["x"],
                          verbose=False, opset_version=18)
onnx.checker.check_model(graph.model_proto, full_check=True)
ep = graph.exported_program
print([str(v) for v in ep.range_constraints.values()])
runner = ep.module()
session = ort.InferenceSession(graph.model_proto.SerializeToString(),
                               providers=["CPUExecutionProvider"])
print(session.get_inputs()[0].shape)
for n in [1,3,4,5,8,128,129]:
    x = torch.arange(1, n+1, dtype=torch.float32).reshape(1,n)
    y = session.run(None, {"x":x.numpy()})[0]
    try:
        runner(x)
        ok = True
    except RuntimeError as e:
        assert "shape[1]" in str(e)
        ok = False
    print(n, ok, m(x).item(), y.item())
PY
```

```output
Applied 1 of general pattern rewrite rules.
['VR[4, 128]']
[1, 'time']
1 False 1.0 1.0
3 False 2.0 2.0
4 True 2.5 2.5
5 True 3.5 3.5
8 True 6.5 6.5
128 True 126.5 126.5
129 False 127.5 127.5
```

第一行打印捕获结果的实际范围约束，最小长度收窄到了 4。第二行是 ONNX Runtime 读到的输入元数据。随后各行的布尔值表示 ExportedProgram 模块是否通过输入检查，最后两列分别来自普通 PyTorch 和 ONNX Runtime。

{{fig:export-range|导出请求写的是 1 到 128。当前导出结果的约束只有 4 到 128。对长度 1、3 和 129 做探针时，ONNX Runtime 仍返回了数值。}}

这个版本的 ONNX 捕获流程可以根据约束失败信息修正动态形状后再尝试导出。最终应核对产物自身的范围。长度三虽得到符合预期的数值，仍在当前 ExportedProgram 声明的范围之外。长度 129 同样可以得到数值，却超出原服务愿意接受的资源预算。动态轴的名字 time 无法单独替代这些条件。

## 让窗口选择成为逐位置计算

这个小算子可以改写为一个长度与输入相同的权重向量。长度 n 时，把从零开始的下标与 n−4 比较。满足条件的位置权重为 1，其余为 0。长度三的阈值为 −1，三个位置全部保留。长度五的阈值为 1，只有位置零被排除。加权和除以有效位置数，恰好得到目标窗口的平均值。

```bash
python - <<'PY'
import torch
import onnx
import onnxruntime as ort

class Pool(torch.nn.Module):
    def forward(self, x):
        n = x.shape[-1]
        w = (torch.arange(n, device=x.device) >= n-4).to(x.dtype)
        return (x*w).sum(dim=1)/w.sum()

m = Pool().eval()
t = torch.export.Dim("time", min=1, max=128)
g = torch.onnx.export(m, (torch.zeros(1,8),), dynamo=True, fallback=False,
                      dynamic_shapes={"x":{1:t}}, input_names=["x"],
                      verbose=False, opset_version=18)
onnx.checker.check_model(g.model_proto, full_check=True)
runtime = ort.InferenceSession(g.model_proto.SerializeToString(),
                              providers=["CPUExecutionProvider"])
run_ep = g.exported_program.module()
print([str(v) for v in g.exported_program.range_constraints.values()])
def serve(x):
    if x.ndim != 2 or x.shape[0]!=1 or not 1 <= x.shape[1] <= 128:
        raise ValueError("shape")
    return runtime.run(None, {"x":x.numpy()})[0].item()

for n in range(1,129):
    x = torch.arange(1,n+1,dtype=torch.float32).reshape(1,n)
    assert run_ep(x).item() == serve(x) == x[:, -4:].mean().item()
print("逐长度通过", 128)
for shape in [(1,0), (1,129), (2,8)]:
    try:
        serve(torch.zeros(*shape))
    except ValueError:
        print("拒绝", shape)
    else:
        raise AssertionError(shape)
PY
```

```output
['VR[1, 128]']
逐长度通过 128
拒绝 (1, 0)
拒绝 (1, 129)
拒绝 (2, 8)
```

在这组版本下，实际捕获范围回到 1 至 128。程序逐一验证这 128 种长度，比较 ExportedProgram、ONNX Runtime 和原始切片参考。非法长度零、129 和批大小二都由服务入口显式拒绝。这里选小整数和可精确表示的结果，便于直接使用相等比较。换成真实浮点特征时要预先约定绝对与相对误差。

改写也有代价。它扫描整个输入，原始切片只需要末尾四项。输入很长时要另测分配和算子时间。若被丢弃的旧帧里可能出现 NaN 或无穷大，乘零不能保证消除它们。此时需要先验证输入或用条件选择排除无效值，再补专门的数值用例。示例的等价范围限定为这批有限的小数值输入。

## 把导出作为一组可回归的验收

保留第一段的故障产物作为负例。验收工具必须能在长度五报告部署值 3、参考值 3.5。若负例也通过，检查探针是否都落在同一侧、输入是否过于对称、比较程序是否把同一个后端跑了两遍。

随后按窗口、分块和填充边界分别取前一位、边界本身、后一位。再改变输入内容，至少加入一处旧帧脉冲和一处新帧脉冲，检查它们何时进入与退出结果。对真实的[流式分块]({{base}}/project/llm-inference/streaming-chunks/)模型，还要比较持续状态与独立片段重算的结果，并在目标设备上复跑。

导出器配套依赖也属于产物记录。本机将 onnx-ir 换为 1.2.0 与上述 onnxscript 组合时，曾在版本转换阶段遇到 PassError。这类错误发生在推理之前，应先单独复现导出、结构检查、会话创建和首次运行四个步骤。保留每步最小输入与工具版本，避免把工具链故障误判为模型的数值误差。
