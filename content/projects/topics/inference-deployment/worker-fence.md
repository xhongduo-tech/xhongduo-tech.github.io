---
title: 旧执行器恢复了，谁还能写入任务结果
summary: 让一个执行进程在领到任务后暂停，另一个进程接管并完成。分别按任务编号、执行器名称和领取代次提交，重现旧结果覆盖、同名重启和外部写入的差别。
points:
  - 用可控时序复现两代执行器竞争
  - 在持久化端原子核对领取代次
  - 区分结果保护和外部操作防重
src: "[Martin Kleppmann 对进程停顿与代次校验的分析](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html) · [SQLite 隔离模型](https://www.sqlite.org/isolation.html) · [SQLite RETURNING](https://www.sqlite.org/lang_returning.html) · [SQLite 写事务](https://www.sqlite.org/lang_transaction.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/tool-outbox, inference-deployment/batch-resume, inference-deployment/graceful-drain]
tags: [长任务, 执行器, 租约, 代次, 并发提交]
---

## 同一个任务先后传回两份结论

一个智能体正在整理一批标注结果。执行器 A 领取任务后开始计算，长时间没有更新心跳。调度端等到约定的有效期过去，把任务交给 B。几分钟后，B 写入新结果，A 却从长暂停中恢复，也交回了自己的版本。用户先看到新结论，刷新后又回到了旧版本。

租约让调度端有机会从失联进程手里接回任务。它不能强制暂停的进程消失，也不能召回已经发出的网络写请求。即使 A 在写入前检查一次自己还有资格，暂停也可能发生在检查和真正写入之间。最重要的一次判断要发生在**接受结果的存储端**，同时完成条件核对和状态改变。

{{fig:lease-gap|逻辑时刻 0，A 领到第 1 代。到 10 时租约允许重新领取，B 成为第 2 代并完成。A 醒来后提交的请求仍携带第 1 代。}}

## 选哪一种过期语义

先把任务表压缩为六个字段。`id` 是任务身份，`gen` 是本次领取的递增代次，`owner` 为执行器名称，`expiry` 是允许接管的时间边界，`state` 区分正在执行与完成，`result` 保存最终引用。

这里选择一种明确的策略。到期后允许其他执行者接管，**接管事务一旦提交，旧代次就不能再写**。如果旧执行者在到期后、接管前刚好完成，允许它先把任务结束。另一种更严格的契约要求到期即失效，那就必须在提交语句里再检查由一致时间源给出的有效期。两个定义在空窗期间的可接受结果不同。

接管时，存储端检查当前状态和到期条件，原子递增代次并把新代次返回给执行器。完成时，执行器原样提交自己领取时取得的代次。在失败后重新读取最新的代次并替换进旧请求，等于把别人的写入资格交给了旧工作。

## 让旧进程停在一个可重复的位置

下面使用 Python 3.12.16 和 SQLite 3.55.0，本例的 `RETURNING` 语法需要 SQLite 3.35 或更新版本。两个真实进程通过独立连接读写临时数据库，时间是程序指定的逻辑值。子进程先领取并提交，再通过标准输出告知父进程，随后在输入管道上等待。此时它没有持有写事务。父进程接管、写入新结果后才让子进程继续。

用这种顺序代替随机休眠，能让每次运行都覆盖同一个危险窗口。父进程先使用新名称 B，随后模拟执行器以相同名称 A 重启。三种模式分别只按任务编号更新、额外检查名称、同时检查代次和执行中状态。

```python
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

child = """
import sqlite3, sys
db = sqlite3.connect("state.db")
with db:
    row = db.execute("update job set gen=gen+1, owner='A', expiry=10 "
                     "where id=1 and expiry<=0 and state='busy' returning gen").fetchone()
print(row[0], flush=True)
input()
where, args = {
    "none": ("id=1", ()),
    "name": ("id=1 and owner='A'", ()),
    "fence": ("id=1 and owner='A' and gen=? and state='busy'", row),
}[sys.argv[1]]
with db:
    cur = db.execute("update job set result='old',state='done' where " + where, args)
print(cur.rowcount)
db.close()
"""

def trial(next_owner, guard):
    with tempfile.TemporaryDirectory() as d:
        db = sqlite3.connect(Path(d, "state.db"))
        db.executescript("create table job(id primary key, gen, owner, expiry, state, result);"
                         "insert into job values(1,0,null,0,'busy',null);")
        with subprocess.Popen([sys.executable, "-c", child, guard], cwd=d,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            first = p.stdout.readline().strip()
            assert first == "1"
            with db:
                gen = db.execute("update job set gen=gen+1,owner=?,expiry=20 "
                                 "where id=1 and state='busy' and expiry<=10 returning gen",
                                 (next_owner,)).fetchone()[0]
            with db:
                ack = db.execute("update job set result='new',state='done' "
                                 "where id=1 and gen=? and state='busy'", (gen,))
                assert ack.rowcount == 1
            reply, _ = p.communicate("\n", timeout=10)
            assert p.returncode == 0
        final = db.execute("select gen,result from job").fetchone()
        db.close()
        return int(reply), final

for owner in ("B", "A"):
    for mode in ("none", "name", "fence"):
        print(owner, mode, trial(owner, mode))
```

```output
B none (1, (2, 'old'))
B name (0, (2, 'new'))
B fence (0, (2, 'new'))
A none (1, (2, 'old'))
A name (1, (2, 'old'))
A fence (0, (2, 'new'))
```

每行中的第一个数是旧进程影响的行数，括号内是任务表里实际留下的代次和结果。只按编号更新时，表面上仍然处于第 2 代，内容却已经被第 1 代覆盖。若排障日志只保存表里的当前代次，没有记录写请求携带的来源代次，这个问题非常难发现。

检查名称挡住了 B 接管后的迟到写入。名称 A 被复用时，又允许旧进程完成。进程编号、容器名称、队列槽位都可能重复使用。任务的历史代次必须随领取递增，不能只保存在执行器的本地内存中，也不能在删除任务后复用同一身份并从零计数。

## 只检查任务尚未完成，够不够

上面的固定时序里，新执行器已经完成，一条 `state='busy'` 也能挡住旧写入。下一步要把旧结果移到接管之后、新结果之前。此时任务仍在执行，状态相同，持有资格的进程已经改变。

以下小程序枚举「接管、第 1 代完成请求、第 2 代完成请求」的相对顺序，限制第 2 代请求只能出现在接管尝试之后。若第 1 代已经完成，接管操作不生效，第 2 代请求仅作为应被拒绝的测试输入。每种规则最多接受一份结果。

{{fig:lease-orders|接管之后、第 2 代完成之前是最容易漏测的空档。两条路径都只接受一份结果，第一条的获胜者却来自已经失效的代次。}}

```python
from itertools import permutations

def accept(order, rule):
    gen = 1
    busy = True
    accepted = []
    for event in order:
        if event == "接管":
            if busy:
                gen = 2
            continue
        if busy and (rule == "状态" or gen == event):
            accepted.append(event)
            busy = False
    return accepted

for seq in permutations(["接管", 1, 2]):
    if seq.index("接管") < seq.index(2):
        print(seq, accept(seq, "状态"), accept(seq, "代次"))

def sink(requests):
    highest = 0
    writes = []
    for gen in requests:
        if gen > highest:
            highest = gen
            writes.append(gen)
    return writes

for seq in [(1, 2, 1), (2, 1, 2)]:
    print(seq, "外部已应用", sink(seq))
```

```output
('接管', 1, 2) [1] [2]
('接管', 2, 1) [2] [2]
(1, '接管', 2) [1] [1]
(1, 2, 1) 外部已应用 [1, 2]
(2, 1, 2) 外部已应用 [2]
```

第一行两种规则都恰好交付一次。只看成功数和重复数，两种表现一样。对照领取记录才知道，左栏接受了过期的第 1 代。第三行则相反，先完成后接管，第 1 代的结果就是应该保留的版本。

## 存储端只知道自己见过什么

程序最后的 `sink` 模拟另一个外部存储，只保留本地已经见过的最大代次。每代只有一次写入。先收到第 2 代，再收到第 1 代，旧写可以拒绝。若外部存储还没见过第 2 代，第 1 代请求先到，单靠本地最高代次无法知道协调端已经完成接管。

这个差别决定了协议适用的范围。若目标是防止更新的值被旧值覆盖，在写入端持久化并原子比较递增代次，可以约束先后次序。若要求从接管瞬间开始旧请求绝不生效，就需要把资格变更与实际写入放进同一一致性边界，或在交接完成前由目标端确认新的边界。若一个代次内允许多条合法写入，还要定义代次内的顺序，不能一律把相同代次当成重复。

更重要的是，先后生效的两代结果都可能已经触发了工具动作。覆盖一份结果文件与再次预留库存的语义完全不同。对同一个批准动作，接管者应继承原来的[业务操作编号]({{base}}/project/inference-deployment/tool-outbox/)，由真正执行动作的一侧核验回执。若把代次直接当业务编号，接管恰好使重复操作看起来像全新委托。

## 接入现有调度器时的验收记录

记录任务身份、领取代次、提交代次、接管事务的完成顺序、受影响行数与最终结果来源。让每个执行器写独立的暂存结果，只有通过条件更新的结果引用才能成为当前版本。旧进程收到零行更新后，应停止发布并根据真实状态判断是迟到、已经完成还是任务被取消。清理暂存数据时也要防止删到当前引用。

再测一次续租竞争。续租同样要附带代次与执行中状态，否则失效的进程可能延长接管者的租约，推迟下一次恢复。最后对照实际运行环境的数据库隔离、失效时间源和外部写入能力。这个实验验证了本机两个进程共享 SQLite 文件时的条件提交，不包含跨机时钟误差、网络分区和多主写入冲突。
