---
title: ConfigMap 已经更新，为什么多数请求还在用旧模板
summary: 沿着配置投影、文件读取、候选验证和请求绑定四层追踪发布。让一份较早的配置故意晚到，检查旧流、新流与回退究竟使用哪一组停止编号。
points:
  - 分辨普通卷、环境变量和子路径挂载的更新行为
  - 验证旧请求保持同一配置且过时任务无法覆盖新版
  - 按请求实际使用的配置核对发布覆盖率
src: "[Kubernetes 的 ConfigMap 更新语义](https://kubernetes.io/docs/concepts/configuration/configmap/) · [更新配置的官方教程](https://kubernetes.io/docs/tutorials/configuration/updating-configuration-via-a-configmap/) · [Kubernetes 1.34 的 AtomicWriter](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/util/atomic_writer.go) · [rename 的链接行为](https://man7.org/linux/man-pages/man2/rename.2.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/chat-template, inference-deployment/weight-match, inference-deployment/cloud-k8s, inference-deployment/rollout]
tags: [Kubernetes, ConfigMap, 热更新, 模板迁移, 发布验收]
---

## 文件里是新版，回答却仍然停在旧位置

推理服务在配置中保存两个互相依赖的值，一项是对话模板，另一项是用来结束回答的词元编号。教学约定模板 A 必须配编号 7，模板 B 必须配编号 9。某次更新以后，运维同学在容器里重新打开文件，读到 B 和 9。用户却报告有些回答仍按 A 的格式生成，还有一些使用 A 开头、按 9 停止。

这两种故障要分开查。第一种可能是某个副本一直持有旧配置。第二种更危险，即使新旧版本各自都正确，单条长请求在开始时读了一次模板，结束时又从已经切换的全局对象里读停止条件，就会拼出一个从没发布过的组合。

## 先确认配置如何到达进程

| 在 Pod 中使用 ConfigMap 的方式 | 更新之后需要核查的动作 |
| --- | --- |
| 作为普通配置卷挂载 | 等待投影更新，应用还要重新读取并激活 |
| 作为环境变量传入 | 已运行进程的取值不会自动变更，需要重启或替换 Pod |
| 用 subPath 挂载其中一个文件 | 该挂载不会接收后续 ConfigMap 更新 |

普通卷的更新也有传播过程。kubelet 周期性同步，并可按配置使用本地缓存。API 已接受更新与某个节点已经看见更新之间没有瞬时等价关系。应分别记录发布序号、各副本最近读到的序号，以及实际开始接受新请求的序号。

{{fig:release-layers|读取路径从配置发布经过节点投影和进程验证，最后由单个请求选择。配置卷里的文件已经更新时，进程与旧请求都可能仍然持有旧值。}}

## 从同一路径读到两份版本

Kubernetes 1.34 的卷写入实现以隐藏目录和符号链接组织版本。下面在支持符号链接的本地文件系统上重建其中一个关键操作。提前写好新目录，再切换通向实际内容的链接。使用 Python 3.12.16 标准库，命名与目录层次均为简化。程序没有启动 kubelet，也没有连接集群。

```python
import json, os
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temp:
    root = Path(temp)
    def publish(revision):
        folder = root/f"settings-{revision}"
        folder.mkdir()
        (folder/"config").write_text(json.dumps({"rev":revision}))
        staging = root/"incoming"
        staging.symlink_to(folder.name, target_is_directory=True)
        os.replace(staging,root/"current")

    def read(path):
        return json.loads(path.read_text())["rev"]

    publish(1)
    path = root/"config"
    path.symlink_to("current/config")
    cached = read(path)
    with path.open() as held:
        print("切换前", cached, json.load(held)["rev"], read(path))
        publish(2)
        held.seek(0)
        print("切换后", cached, json.load(held)["rev"], read(path))
    print("重新读入", read(path))
```

```output
切换前 1 1 1
切换后 1 1 2
重新读入 2
```

切换后，进程已经缓存的整数还是 1。把之前打开的文件倒回开头读，也还是 1。只有沿路径重新打开才读到 2。若应用启动时只打开一次文件，定时 seek 后再读，日志会显示每隔几秒都在检查，却始终拿不到新版本。

实际应用可在收到变化信号后重新按路径打开，并且定期核对当前版本，避免一次漏通知就永远停留在旧状态。不要把实现内部的目录名称写成程序必须依赖的外部协议。涉及多个互相约束的值时，优先打包为同一份可独立验证的配置对象，避免分开打开多个文件时跨过更新边界。

## 先到的验证任务，可能最后才完成

重新读取以后还要解析模板、检查词表、试跑短输入。假设序号 2 对应的验证很慢，序号 3 已经先完成并激活。若每个验证任务都在结束时直接覆盖全局状态，序号 2 会反过来把序号 3 挤掉。

用一个应用自己分配的单调发布序号管理顺序。这里的序号由同一个发布方维护，与 Kubernetes API 的 resourceVersion 是不同的字段。模板内容可以回退，发布序号仍向前。序号相同且内容相同是重复通知，序号相同而内容不同则要求人工追查冲突。

{{fig:release-order|第 2 版验证暂停。第 3 版先激活，第 2 版恢复后必须重新检查当前序号。第 4 版组合不兼容，最后用序号 5 正式回退到 A 与 7。}}

```python
import asyncio
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    seq: int
    template: str
    stop: int

async def main():
    live = Config(1,"A",7)
    required = {"A":7,"B":9}
    parsed, proceed = asyncio.Event(), asyncio.Event()
    async def reload(candidate, pause=False):
        nonlocal live
        if pause:
            parsed.set()
            await proceed.wait()
        if required.get(candidate.template) != candidate.stop:
            return "不兼容"
        if candidate.seq == live.seq:
            return "重复" if candidate == live else "同序号冲突"
        if candidate.seq < live.seq:
            return "过时"
        live = candidate
        return "激活"

    saved = live
    older = asyncio.create_task(reload(Config(2,"A",7), True))
    await asyncio.wait_for(parsed.wait(), 2)
    print(await reload(Config(3,"B",9)), live.seq)
    proceed.set()
    print(await older, live.seq)
    for cfg in [Config(3,"B",9), Config(3,"A",7), Config(4,"B",7)]:
        print(await reload(cfg), live.seq)
    print("混读", saved.template, live.stop)
    print("旧请求", saved.template, saved.stop, "新请求", live.template, live.stop)
    print("回退", await reload(Config(5,"A",7)), live.seq)

asyncio.run(main())
```

```output
激活 3
过时 3
重复 3
同序号冲突 3
不兼容 3
混读 A 9
旧请求 A 7 新请求 B 9
回退 激活 5
```

在这个单线程事件循环里，候选验证结束后的序号比较和赋值之间没有 await。保存当前不可变对象的引用，就能把模板与停止条件绑定给同一个请求。输出中的混读一行故意从旧对象取 A、从新对象取 9。只要请求后半段仍去读取全局停止编号，前面的版本检查就无法阻止这次混读。

实际配置若包含可修改的列表或字典，冻结最外层并不足够。需要把内部结构也固定，或为请求提供隔离的快照。若回调来自其他线程，比较与交换要有明确的同步保护。多进程服务还需让每个独立执行进程都报告生效版本，不能只读取主进程的状态。

## 更新覆盖率究竟按什么加权

假设发布目标是序号 3。四个副本在一个观察窗内状态固定。表中最后一项记录各副本新接收的请求数，依次为 25、15、60、0。排除窗前已经开始的长流，并假设每条新请求都绑定该副本当时生效的版本。

```python
from fractions import Fraction

entries = [
    ("甲", 3, 3, 25),
    ("乙", 3, 3, 15),
    ("丙", 3, 1, 60),
    ("丁", 1, 1, 0),
]
total = sum(n for _,_,_,n in entries)
for name,field in [("卷",1), ("进程",2)]:
    selected = [row for row in entries if row[field] == 3]
    print(name, "副本比例", Fraction(len(selected), len(entries)),
          "按请求加权", Fraction(sum(r[-1] for r in selected), total))
print("已投影未生效", [k for k,vol,live,_ in entries if vol==3 and live!=3])
print("未承载", [k for k,_,_,n in entries if not n])
```

```output
卷 副本比例 3/4 按请求加权 1
进程 副本比例 1/2 按请求加权 2/5
已投影未生效 ['丙']
未承载 ['丁']
```

四个副本有三个看到了新文件，恰好覆盖全部新请求。真正在进程里激活新版的只有两个，合计承接 40 次请求。其余 60 次都落在文件已经更新但尚未生效的丙副本上。丁暂时没有承载流量，不能因此推断它下次进入调度时一定正确。

现实里副本会在观察窗中途切换，不能用结束时的一份状态乘以整窗请求量。按请求开始时绑定的版本分别计数，再单列跨越切换点的旧流，观察它们能否正常排空。若网关、分词服务和生成引擎分别装载配置，还要核对同一条尝试在各层使用的版本组合。

## 一次可撤回的发布演练

先保持一条 A 流等待后续输出，激活 B，再新建一条短流。要求旧流仍按 7 停止，新流按 9 停止，两者同时能回查到各自的模板与尝试编号。重复发送 B 的通知，生效记录不能多一次。恢复被刻意延迟的旧任务，生效序号不能下降。

然后提交一份 B 与 7 的错误组合，确认没有新请求绑定它，进程报告验证失败但先前配置仍然可用。最后用更高序号回退，观察下一条请求是否重新绑定 A 和 7。若文件版本已经一致而行为仍有分歧，继续查[模板分词结果]({{base}}/project/inference-deployment/chat-template/)与[模型加载状态]({{base}}/project/inference-deployment/weight-match/)。若只有个别副本从未看到新文件，先回到挂载方式和节点传播层排查。
