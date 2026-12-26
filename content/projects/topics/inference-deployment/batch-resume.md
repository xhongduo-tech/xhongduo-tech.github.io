---
title: 十万条离线推理中途断电，重跑时从哪里继续
summary: 用 SQLite 保存逐项结果，在写入后提交前主动制造异常，观察重复推理与重复交付的区别，处理乱序完成、配置升级和结果导出。
points:
  - 任务身份与运行版本
  - 事务提交前后的故障
  - 按输入清单核对交付
src: "[Python sqlite3 接口](https://docs.python.org/3/library/sqlite3.html) · [SQLite 的事务语义](https://www.sqlite.org/lang_transaction.html) · [SQLite 的 UPSERT](https://www.sqlite.org/lang_upsert.html)"
verified: 2026-12-26
updated: 2026-12-26
math: false
ran: Python 3.12.16
see_also: [inference-deployment/retry-budget, inference-deployment/model-prep, ai-servers/async-checkpoint, inference-deployment/acceptance]
tags: [批量推理, SQLite, 断点恢复, 事务]
---

## 最后写入的行号不一定代表进度

一个离线任务要为十万条文档生成摘要。为了提高吞吐，程序按长度分桶，再由多个工作进程并行调用模型。任务运行到一半，机器重启。最后一条日志显示第 86,241 号文档完成了。下一次运行应该从 86,242 开始吗？

把规模缩到四条。原始输入顺序是 A、B、C、D，模型按长度优先返回 D、A、C、B。刚写完 D 就失败，若把最大完成行号当作全局进度，恢复程序会认定整批任务已经结束。换成记录完成数量也有问题，第一条完成的是 D，跳过输入清单开头的一条，漏掉的恰好是 A。

只有严格顺序提交并保证此前每一项都完成，单一的高水位才代表连续前缀。对允许乱序返回的任务，更稳妥的恢复条件是**从这一版输入清单里，扣除已经按相同执行条件提交且验收通过的结果**。恢复的对象是缺失的集合。

{{fig:resume-order|原始顺序 A、B、C、D 与完成顺序不同。发生中断时，D 已提交，A 已计算却没有提交，恢复集合仍然包括 A、B、C。}}

## 先给一次结果定义身份

假设清单为每份文档提供稳定的编号。若下一批修订了其中一份文档但沿用相同编号，旧摘要就可能被误用。可以额外记录输入修订号，或直接使每一版输入清单不可变。以下实验采用不可变清单，并把它的版本纳入运行标识。

输出还受模型制品、分词器、提示模板、解码规则和结果校验器影响。把这些配置固定成一份运行说明，为它分配稳定版本。重试同一项时继续使用原版本，改变模板重新生成时分配新版本。若每条输入本来就需要五个独立采样，采样序号也属于结果身份，否则后四个样本会被当成重复结果。

一次尝试另有自己的身份，用来记录工作进程、耗时、失败原因与服务侧请求标识。结果表允许每个逻辑项有一份可交付结果，尝试表则允许多条记录。两者不能共用同一个唯一约束，否则恰好会丢失排查重试开销需要的证据。

## 在提交前故意中断一次

下面使用 Python 标准库和临时文件创建数据库。程序先提交 D，再让 A 在插入结果之后、事务提交之前抛出异常。关闭连接，重新打开同一文件，按原始输入顺序检查缺失并补齐结果。最后模拟一份迟到的重复返回，以及切换到第二版运行配置。

```python
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

items = list("ABCD")
calls = Counter()
sql = ("INSERT INTO result(run, item, answer) VALUES (?, ?, ?) "
       "ON CONFLICT(run, item) DO NOTHING")

def missing(db, run):
    done = {r[0] for r in db.execute(
        "SELECT item FROM result WHERE run = ?", (run,))}
    return [x for x in items if x not in done]

def infer(db, item, fail=False):
    calls[item] += 1
    value = f"{item}-{calls[item]}"
    with db:
        db.execute(sql, ("v1", item, value))
        if fail:
            raise RuntimeError("before commit")

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "job.sqlite"
    db = sqlite3.connect(path, autocommit=False)
    db.execute("CREATE TABLE result(run TEXT NOT NULL, item TEXT NOT NULL,"
               "answer TEXT NOT NULL, PRIMARY KEY(run, item))")
    db.commit()
    infer(db, "D")
    try:
        infer(db, "A", fail=True)
    except RuntimeError as exc:
        print(exc)
    db.close()
    db = sqlite3.connect(path, autocommit=False)
    print("恢复", missing(db, "v1"))
    for x in missing(db, "v1"):
        infer(db, x)
    with db:
        db.execute(sql, ("v1", "D", "late"))
    rows = dict(db.execute("SELECT item, answer FROM result WHERE run='v1'"))
    print([rows[x] for x in items], "调用", sum(calls.values()))
    print("变更版本", missing(db, "v2"))
    assert rows["D"] == "D-1" and calls["A"] == 2
    assert not missing(db, "v1")
    db.close()
```
```output
before commit
恢复 ['A', 'B', 'C']
['A-2', 'B-1', 'C-1', 'D-1'] 调用 5
变更版本 ['A', 'B', 'C', 'D']
```

程序使用 Python 3.12 引入的 autocommit 参数，明确关闭自动提交。连接作为上下文管理器时，正常退出提交，异常退出回滚。它不会替我们关闭连接，因此两次都显式调用 close。模型计算用计数器模拟，故意放在数据库写入之前。

注意 A 的最终内容来自第二次计算。第一次虽已计算出结果，写入事务却没有完成。重复执行无法只靠本地唯一约束消除。D 的迟到返回也没有替换原值，因为这里明确定义了第一个通过校验并成功提交的结果生效。若业务要求保留所有版本或按质量选优，冲突处理就要换成另一套规则。

{{fig:resume-commit|外部模型调用、结果写入和事务提交分处三个时点。模型返回后到本地提交前的故障可以导致再次计算，唯一约束保护的是已提交结果。}}

## 这个实验没有模拟真正的断电

异常回滚和重新打开文件，可以验证程序的事务边界。它没有测试操作系统缓存、磁盘持久化、文件系统和数据库日志在突然掉电时的表现。更接近生产的演练可以使用独立的测试数据库，在隔离工作进程完成写入前后分别强制停止它，再由另一进程核对清单与已提交结果。主机失电还需在具备故障注入条件的环境中另外验证。

若结果文件很大，选择把响应存到对象存储，只在数据库留路径，则出现了第二个提交边界。先登记完成再上传，可能留下指向不存在对象的记录。先写入独立不可变对象，确认可以读取后再提交引用，故障时可能遗留无人引用的对象。后者可以用延迟清理任务处理，同时为仍在提交中的对象保留保护期。

同样，若模型调用会触发业务动作，不能把唯一结果行当成外部动作只执行一次的证明。需要下游配合稳定的幂等标识或提供按操作标识查询结果的能力。若结果不可确认，应单独标记待核对，避免无限重试。

## 提交频率要付出什么代价

每次提交固定耗时若为四毫秒，十万项逐条串行提交的固定开销为四百秒。每五十项统一提交，固定开销理论上降为八秒，前提是其余成本不变。代价是故障时一个尚未提交的批次最多可能有五十条已计算结果需要重跑。如果多个工作进程各自攒一批，尚未登记的范围还要把它们合起来计算。

SQLite 适合这个单机恢复演示。多个读取者可以共存，写事务仍要串行协调。不要为了防止重复调用就让一次数据库写事务跨越整个模型推理。推理耗时波动很大，慢调用可能阻止其他结果及时落库。可以让计算进程把完成项送给单独的写入者，以批量和最长等待时间双重限制提交。

若多台机器竞争同一个任务，单纯的查询缺失再执行会让两个进程同时看到相同的缺口。可在具备所需并发语义的存储中增加带期限的领取记录，提交时核对领取代次，防止旧执行者恢复后覆盖新结果。领取超时仍然可能触发重复计算，运行账单应该按尝试计，交付数量按逻辑项计。

## 最终导出也需要验收

导出前分别核对缺失项、意外项、重复项和失败项。仅比较总行数不够，漏掉 A 又重复 D 时总数仍可能正确。按原始清单顺序重新组织结果，保留文档版本、运行版本和校验状态。将新产物写到独立位置，读回并核对成功后再更新对外可见的版本。

如果旧版已经用于下游日报，失败的重跑不应让旧版消失。可以对照[全书第 2.2.2 节]({{base}}/book/2-2/s2/)里的输入保护思路，给导出流程再增加一次失败演练。验收时应能解释每个缺口为何存在、每次重算由什么触发，以及读者此刻下载的到底是哪一版完整结果。
