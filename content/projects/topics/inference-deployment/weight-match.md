---
title: 加载权重时报错，旧模型真的还在吗
summary: 从临时文件装入线性层，重现缺键、形状错误和部分覆盖。继续检查权重共享与优化器引用，找出严格加载通过之后仍会改变模型行为的两类故障。
points:
  - 把加载失败与旧状态保持分开验收
  - 检查共享权重的值与对象身份
  - 用一次梯度更新验证优化器仍指向当前参数
src: "[PyTorch 2.8 的 load_state_dict](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict) · [模块加载实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/module.py) · [参数交换开关](https://docs.pytorch.org/docs/2.8/future_mod.html) · [Safetensors 共享张量](https://huggingface.co/docs/safetensors/en/torch_shared_tensors)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/model-prep, inference-deployment/projected-release, ai-servers/mapped-weights, ai-servers/checkpoint-publish]
tags: [权重加载, PyTorch, 参数共享, 回滚, 优化器]
---

## 热更新失败后继续用旧对象

一个推理服务尝试把新检查点装入正在使用的模型。加载抛出 RuntimeError，异常处理保留原有模型对象，版本标签仍写旧版。监控显示进程没退出，接口也能正常返回。此时继续接流量安全吗？

把判断条件写具体。假设原来是线性函数，两个输入的权重都是 1，偏置为 4。输入固定为 1 和 2，旧输出应为 7。新权重是 3 和 5，偏置为 7，新输出应为 20。如果更新失败以后输出为 17，就说明线上已经出现第三种状态。仅仅保留对象引用并没有保住原来的内容。

## 制作合法文件，故意放进错误的层定义

下列三个实验使用 Python 3.12.16 和 PyTorch 2.8.0 的 CPU 路径。第一段还用到 safetensors 0.8.0。文件在临时目录创建，所有张量都由代码生成。每次测试重新构造模型，避免上次修改影响下一轮。

{{fig:weight-half|同样输入下，保持旧权重应输出 7，完整的新权重应输出 20。只改到权重却没有成功替换偏置时，会得到 17。}}

```bash
python - <<'PY'
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file

def build():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.fill_(4)
    return model

def trial(folder, key, bias, strict):
    m = build()
    path = str(Path(folder)/"tiny.safetensors")
    save_file({"weight":torch.tensor([[3., 5.]]), key:torch.tensor(bias)}, path)
    candidate = load_file(path)
    try:
        report = m.load_state_dict(candidate, strict=strict)
        print("缺项", report.missing_keys, "多项", report.unexpected_keys)
    except RuntimeError as e:
        print("异常", "形状" if "size mismatch" in str(e) else "键")
    print(m.weight.tolist(), m.bias.tolist(), m(torch.tensor([1., 2.])).item())

with TemporaryDirectory() as folder:
    trial(folder, "bias", [7.], True)
    trial(folder, "offset", [7.], False)
    trial(folder, "offset", [7.], True)
    trial(folder, "bias", [7.,8.], False)
PY
```

```output
缺项 [] 多项 []
[[3.0, 5.0]] [7.0] 20.0
缺项 ['bias'] 多项 ['offset']
[[3.0, 5.0]] [4.0] 17.0
异常 键
[[3.0, 5.0]] [4.0] 17.0
异常 形状
[[3.0, 5.0]] [4.0] 17.0
```

第一组文件和目标层完全匹配，严格加载成功。第二组文件把 bias 改成 offset，关闭严格检查后，返回值同时报告缺少 bias 和多出 offset。旧偏置 4 留在原位，新权重已经复制进去，因此得到 3×1 + 5×2 + 4 = 17。

第三组保留同样的键名故障并开启严格检查。程序这次确实抛错，但检查模型状态，输出仍是 17。第四组把键名改回正确形式，换成含两个元素的偏置。即使关闭严格检查，这个普通线性层也会因为形状不兼容而抛错。更早处理的权重同样没有自动回退。

在这个版本的普通模块实现中，装载会逐项处理状态，复制或替换可以成功的项目，收集出错信息，最后统一报告。发生错误时已经写入多少，与模块结构、遍历顺序、钩子和具体错误有关。不能把「报错时一定只改了第一层」当成可依赖的行为。

## 严格加载通过，两个名字还指向同一个参数吗

语言模型可以让输入嵌入和输出投影共享一份权重。下一段构造三个词元、二维隐藏状态的小模型。它在初始化时让两个模块的 weight 指向同一个 Parameter。待加载的字典却刻意给两个键提供形状相同、内容相互冲突的独立张量。

```bash
python - <<'PY'
import torch
from torch import nn

class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(3,2)
        self.readout = nn.Linear(2,3,bias=False)
        self.readout.weight = self.embed.weight

for assign in [False,True]:
    m = Pair()
    src = {"embed.weight": torch.ones(3,2), "readout.weight": torch.full((3,2),2.)}
    report = m.load_state_dict(src, strict=True, assign=assign)
    assert not report.missing_keys and not report.unexpected_keys
    print(assign, m.embed.weight is m.readout.weight, m.embed.weight[0].tolist(),
          m.readout.weight[0].tolist())
PY
```

```output
False True [2.0, 2.0] [2.0, 2.0]
True False [1.0, 1.0] [2.0, 2.0]
```

两次严格检查都通过了。默认复制方式保留对象共享关系，但在这份模块注册顺序下，后加载的输出权重把先前的输入权重覆盖成全 2。改成 `assign=True` 后，两套值都留下了，原有的同一对象关系却消失了。用不同的加载钩子、显式重新绑定或专门的模型加载接口，结果可能改变。

{{fig:weight-tie|左侧按模型原有对象复制，两个名字最终都读到后写入的 2。右侧从冲突字典分别替换参数，两个名字开始读到不同的值。}}

对声明必须共享的层，先核对来源格式是只存一份，还是会把两个键都写出来。若两份都存在且模型要求严格共享，内容冲突就应拒绝，而非依赖加载顺序选一个。若格式只存一份，应使用相应的模型级加载规则恢复共享。Safetensors 提供处理共享张量的 save_model 与 load_model，第一次实验里的普通 save_file 用于独立张量。

完成加载之后还要按架构检查约定。若要求同一个可训练参数，数值相同不足以证明是同一个对象。若架构本就允许切片或转置视图，则要按实际的存储、偏移和步长关系检查，不能一律用对象相等作结论。

## 继续训练时有一份旧引用

最后把模型缩到单个权重。预先建立优化器，再装入值为 3 的双精度张量。输入是 2，直接对线性输出求导，得到权重梯度 2。按照学习率 0.25 做一次普通 SGD，期望新权重为 2.5。

```bash
python - <<'PY'
import torch
from torch import nn

assert not torch.__future__.get_swap_module_params_on_conversion()
for assign, rebuild in [(False,False), (True,False), (True,True)]:
    model = nn.Linear(1,1,bias=False)
    def optimizer():
        return torch.optim.SGD(model.parameters(), lr=0.25)
    opt = optimizer()
    model.load_state_dict({"weight": torch.tensor([[3.]],dtype=torch.float64)},
                          assign=assign)
    if rebuild:
        opt = optimizer()
    same = opt.param_groups[0]["params"][0] is model.weight
    model(model.weight.new_tensor([2.])).sum().backward()
    opt.step()
    print(assign, rebuild, model.weight.dtype, same,
          model.weight.grad.item(), model.weight.item())
PY
```

```output
False False torch.float32 True 2.0 2.5
True False torch.float64 False 2.0 3.0
True True torch.float64 True 2.0 2.5
```

从左到右分别是是否使用 assign、是否重新建立优化器、装载后的数据类型、优化器与当前参数是否为同一对象、当前梯度和更新后的权重。第二行最容易漏检。前向正确、梯度正确，执行 step 也没有报错，模型权重却仍为 3。

这里固定了 PyTorch 2.8 默认的参数交换开关。复制路径保留目标层的单精度，替换路径采用来源张量的双精度，并且可能换掉优化器保存的参数对象。在该条件下应完成参数加载和必要的重新绑定后，再创建优化器。若是训练恢复，还需对应加载动量等状态并核对参数组顺序。重新创建一个空优化器并不能恢复训练轨迹。

## 把异常留在候选对象里

先按[模型准备流程]({{base}}/project/inference-deployment/model-prep/)核对来源、分片与结构。对目标架构逐项检查键名、形状、精度转换、共享约定与持久缓冲。允许缺省的项目需列出名字和恢复规则，不能用一个全局宽松开关掩盖未知差异。

然后在与线上隔离的候选实例中加载，逐项验证预期关系，再用固定输入比对中间结果和输出。加载失败后丢弃候选，旧实例仍要跑一次基线，证实值为 7。加载成功则要求候选输出 20、旧实例仍输出 7，切换后新请求才读到 20。若两份模型共享可写映射，连不同对象也可能互相影响，需进一步核查[映射文件的写入边界]({{base}}/project/ai-servers/mapped-weights/)。

资源不足以容纳两份模型时，可以把候选放到另一个副本，或排空流量后重新装载。需要提前准备失败时从已知良好版本重建的时间预算。原地加载抛错时直接清除错误计数、继续使用原对象，会让版本标签变成没有经过验证的承诺。
