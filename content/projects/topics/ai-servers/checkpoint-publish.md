---
title: 存档分片都在，进程却死在发布前，应该恢复哪一代
summary: 用子进程在五个位置中断同一套发布流程，分清目录可见性、提交指针和持久化。再用并发读取反例说明，单次原子替换为什么还挡不住跨代混读。
points:
  - 把分片写入与代次发布分开
  - 本机注入进程退出并检查混代
  - 保护加载中的旧代与跨机恢复
src: "[Python 3.12 的 replace 与 fsync](https://docs.python.org/3.12/library/os.html) · [Linux fsync 的目录语义](https://man7.org/linux/man-pages/man2/fsync.2.html) · [rename 与 NFS 限制](https://man7.org/linux/man-pages/man2/rename.2.html) · [PyTorch 2.8 文件系统写入器](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/filesystem.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/async-checkpoint, ai-servers/checkpoint-contention, ai-servers/elastic-restart, ai-servers/reshard-layout]
tags: [检查点, 故障注入, 文件系统, PyTorch, 恢复]
---

## 清单和承诺之间还差一步

凌晨两点训练节点退出。共享目录里有两代文件。第 40 步的模型、优化器和清单都在，第 60 步看起来也一样齐全。负责存档的进程最后一行日志是「所有分片写入完成」。恢复工具按目录编号降序扫描，挑了第 60 步。结果一部分工作者开始续训，另一些却找不到对应的数据位置。

要先定一个不依赖猜测的规则。本页的规则是：**只有当前发布指针明确指向的代次，才进入默认恢复候选。** 读者还必须验证该代是否完整。未发布的新目录即便文件齐全，也不参与自动选择。若当前代验证失败，报错或按事先保留的已提交历史回退，不从旁边随手找一份同名分片补齐。

在[异步保存]({{base}}/project/ai-servers/async-checkpoint/)中，训练器已经区分何时可以继续修改模型、何时存储写入才完成。本页继续处理后一件事。即使存储层已返回成功，部署方仍可能要在模型分片、优化器状态、样本清单与外部进度之间做一次统一发布。

{{fig:publish-stages|先写独立目录，再从小指针发布它。完成两个分片、写完索引、替换指针、确认目录更新分别是不同事件。}}

## 先写好永远不会原地修改的那一代

假设只有一个合法发布者，存档位于同一支持原子重命名和目录同步的本地文件系统。第一代叫 `g1`，第二代叫 `g2`。每一代有自己独立的目录。写入器只创建新文件，不覆盖当前读者可能正在使用的文件。

1. 在新目录写模型和优化器两份数据，刷新语言层缓冲，再对文件执行 `fsync`。完整系统还应等待每个分片持有者确认相同代次和逻辑步。
2. 根据**预期集合**生成清单，记录分片身份与校验信息。同步清单、代次目录和新目录所在的上级目录。只列出恰好看见的文件，会让缺失分片看起来像合法的小模型。
3. 在同一父目录写指针临时文件，同步其内容，再用 `os.replace` 替换 `current`。临时文件与目标位于同一文件系统。读者打开这个名字时，可以读到旧值或新值。
4. 同步父目录后才向上层确认发布。Linux 的 `fsync` 手册特别区分文件内容与包含该文件的目录项。仅同步数据文件无法替代目录同步。不同平台能提供的断电持久性仍须另查。

若写入或同步失败，停止向上游报告成功。发布者发生超时后，先从存储侧确认当前代次。尤其在远程文件系统上，返回失败与操作从未生效并非一一对应。不要在不知道指针现值的情况下覆盖一个已经发布的目录。

## 在退出码和实际可见状态之间做一次对照

以下程序只用 Python 3.12 标准库。每轮在全新临时目录里创建 `g1`，让子进程尝试发布 `g2`。`os._exit(17)` 让写入进程在指定位置直接退出，父进程仍然存活，随后重新打开文件。代码要求平台支持打开目录并执行 `fsync`，已在本机 macOS 上实跑。这个小协议用于研究文件系统边界，不能拿来解析真实训练框架的存档格式。

```python
import json, subprocess, sys, tempfile, zlib
from pathlib import Path

worker = r'''
import json, os, sys, zlib
from pathlib import Path

def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def store(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def stop(point):
    if point == sys.argv[2]:
        os._exit(17)

gen = sys.argv[1]
folder = Path(gen)
folder.mkdir()
checks = {}
for name in ("model", "optim"):
    data = (name + ":" + gen).encode()
    store(folder / name, data)
    checks[name] = zlib.crc32(data)
    stop(name)
store(folder / "index", json.dumps(checks).encode())
sync_dir(folder)
sync_dir(".")
store(Path("next"), gen.encode())
stop("ready")
os.replace("next", "current")
stop("visible")
sync_dir(".")
'''

def read(root):
    gen = (root / "current").read_text()
    folder = root / gen
    expected = json.loads((folder / "index").read_text())
    if set(expected) != {"model", "optim"}:
        raise ValueError("分片清单不完整")
    for name, check in expected.items():
        data = (folder / name).read_bytes()
        if zlib.crc32(data) != check or data != (name + ":" + gen).encode():
            raise ValueError("分片内容不符")
    return gen

for point in ("model", "optim", "ready", "visible", "done"):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        command = [sys.executable, "-I", "-c", worker]
        subprocess.run(command + ["g1", "done"], cwd=root, check=True)
        rc = subprocess.run(command + ["g2", point], cwd=root).returncode
        assert rc == (0 if point == "done" else 17)
        actual = read(root)
        assert actual == ("g2" if point in ("visible", "done") else "g1")
        print(point, rc, actual)
        if point == "done":
            (root / "g2" / "optim").write_bytes(b"optim:g1")
            try:
                read(root)
            except ValueError as err:
                print("同长度混代", err)
            else:
                raise AssertionError("误收坏存档")
```

```output
model 17 g1
optim 17 g1
ready 17 g1
visible 17 g2
done 0 g2
同长度混代 分片内容不符
```

前两次分别在模型写完、优化器写完后退出。第三次连新索引和下一代指针都已写好，尚未替换当前指针。三次均读到 `g1`。第四次退出在名字替换之后，父进程读到 `g2`，可是子进程退出码依然是 17。仅凭退出码判断「第二代没有生效」，会把已可见的发布当成一次失败的空操作。

最后一例完成发布后，故意将优化器内容换成等长的上一代数据。只比文件名和大小会漏掉它。本例检查校验值，并利用已知测试格式精确比较字节。CRC 只用于发现意外损坏，不能用来证明文件来源。真实清单还应验证模型与优化器分片各自的归属、形状、格式版本、全局进度和数据位置是否符合本次恢复请求。

!!! warning "进程退出实验没有切断存储设备的电源"
    第四行只说明同一运行系统上的另一个进程看到了新名字。系统缓存、存储控制器和远程服务并未一起失效。不能据此断言替换后省略目录同步是安全的，也不能从这里推断所有节点同时可见。

## 每次读取都原子，仍会拼出不存在的模型

假设写入器严格遵守发布方案。加载器先打开 `current`，读模型。接着它又打开一次 `current`，读优化器。最后一次再读数据游标。若新代正好在两次打开之间发布，每个结果都可以完整且合法，但这三项从未作为一组同时存在。

{{fig:publish-readers|上排每个文件前重新查询指针，下排在一次恢复开始时固定代次。发布恰好落在模型和优化器读取之间，只有上排混读。}}

在三个读取操作之前、之间和之后各插入一次发布。第一列是发布前已经完成的读取次数，后两列分别是逐次查指针和固定一次代次的结果。

```python
def read(cut, pin):
    current = "g1"
    saved = None
    seen = []
    for index, name in enumerate(("model", "optim", "cursor")):
        if index == cut:
            current = "g2"
        if saved is None or not pin:
            saved = current
        seen.append(saved)
    return tuple(seen)

for cut in range(4):
    wrong, fixed = read(cut, False), read(cut, True)
    print(cut, wrong, fixed)
    assert len(set(fixed)) == 1
    assert (len(set(wrong)) != 1) == (cut in (1, 2))
```

```output
0 ('g2', 'g2', 'g2') ('g2', 'g2', 'g2')
1 ('g1', 'g2', 'g2') ('g1', 'g1', 'g1')
2 ('g1', 'g1', 'g2') ('g1', 'g1', 'g1')
3 ('g1', 'g1', 'g1') ('g1', 'g1', 'g1')
```

分布式恢复还要将这条规则从一名读者扩展到所有节点。由协调者选出一个已经发布的代次和同一份清单版本，分发给参与者。各节点按明确路径加载，汇总实际看到的代次、计划版本和成功状态。某个节点打不开目标时，应等待、报告不可用或全组重新选择。若它自行回退一代，混读会从本地进程扩大到整个训练组。

## 旧代至少要保留到什么时候

固定一次代次可以阻止读者主动换代，却无法阻止清理任务删掉仍在加载的旧目录。若加载者只读完了模型，尚未打开优化器，即使系统能保持已打开文件可读，也救不了下一次按路径打开。因此需要恢复任务登记、保留窗口或其他能覆盖最长加载时间的策略。还要处理登记者失联，防止清理无限期停摆。

PyTorch 2.8 的 `FileSystemWriter` 列明了目录与文件创建的假设，`sync_files` 默认开启。若使用该写入器，应让框架完成其元数据和分片提交，再在外层建立训练任务的发布记录。不要手工修改框架内部元数据。多写入者还要额外限制旧协调者迟到发布的能力，普通 `replace` 无法比较「我读到的旧代」与「现在的实际当前代」。

跨节点验收至少复做三件事。在一个节点上完成写入后立即由另一个节点读取，量首次取得完整清单的时间。让一个读者固定旧代后延迟取最后一块，在发布新代与正常清理并行时验证它仍能完成。最后用[真实恢复程序]({{base}}/project/ai-servers/elastic-restart/)核对第一步有效更新及最终动量。只有文件完整、全组一致、训练轨迹可接续，才算拿到了可以工作的恢复点。
