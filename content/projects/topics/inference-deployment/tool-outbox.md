---
title: 工具已经扣了库存，智能体却没收到回执
summary: 把任务库和工具库放入两个独立的 SQLite 文件，在三个提交边界强制退出子进程。重启后实际查询库存和待发任务，验证哪一处必须保存业务回执。
points:
  - 在本地事务内同时记录意图和待发事件
  - 用进程退出重现远端已提交但本地未确认
  - 校验重试参数与首次提交的结果
src: "[AWS 事务发件箱模式](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html) · [AWS 关于迟到重试与相同标识不同意图](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) · [SQLite 事务](https://www.sqlite.org/lang_transaction.html) · [Python 3.12 sqlite3](https://docs.python.org/3.12/library/sqlite3.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/retry-budget, inference-deployment/worker-fence, inference-deployment/agent-traces, inference-deployment/batch-resume]
tags: [智能体, 工具调用, 事务发件箱, 业务回执, 幂等]
---

## 日志里只有一次成功，仓库却少了八件

用户确认预留四件库存。智能体发起工具调用，服务长时间没有返回，于是后台恢复任务并重发。第二次立即成功，智能体向用户报告预留四件。库存从十件降到了两件。

只看[请求轨迹]({{base}}/project/inference-deployment/agent-traces/)能还原调用次数，却未必知道第一次调用是否已经修改了库存。对一个可能改变外部状态的工具，需要把三项事实分开记录。用户批准了哪一次动作，执行方究竟应用过几次，调用方收到了哪一份结果。三者很容易在进程退出或响应丢失时出现分歧。

## 最先补上的是本地缺口

常见程序把任务写入数据库，接着把请求交给工具队列。如果第一步完成后进程退出，任务可能永远没有对应事件。把两步对调，队列又可能先消费一条最终未能提交的任务。

事务发件箱的做法是把**已批准的业务意图和待发事件写入同一个本地事务**。提交之后，后台扫描未完成的事件，再交给工具。扫描器崩溃后仍然能查到未完成的工作。这个设计解决了意图与发送责任之间的缺口，却留下另一个窗口。接收工具的数据库提交成功，发送方的完成标记还没来得及更新。

{{fig:outbox-gap|两个文件分别代表智能体和工具的状态。第一次提交把意图与待发记录绑定。工具提交与本地确认之间发生故障时，重启后会再次发送同一个事件。}}

可以在发送前先写「完成」来防重吗？那样一旦写完却没有真正送出，恢复程序就会跳过这次操作。从调用方单独看到的超时，无法区分「工具没有收到」和「工具已经做完」。这个分歧要到保存真实库存的那一侧解决。

## 在三个位置真正结束进程

以下用 Python 3.12.16 和本机 SQLite 3.55.0。程序只在临时目录创建两个文件，不联网，不操作真实库存。父进程准备数据库，子进程执行一次固定委托，按参数调用 `os._exit` 主动离开，不执行正常退出时的清理逻辑。父进程随后查库，再用**同一个业务编号**重放两次。

为了单独观察重复提交，商品只有一种，库存初值固定为 10，数量固定为 4。工具每次都尝试插入编号唯一的回执。`off` 表示即使回执已经存在也照常扣减，`on` 只在本次确实插入新回执时扣减。回执和扣减用工具库自己的事务完成。

```python
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

worker = """
import os, sqlite3, sys
stop, dedup = sys.argv[1:]
a = sqlite3.connect("agent.db")
b = sqlite3.connect("tool.db")
with a:
    a.execute("insert or ignore into intent values (1, '提交')")
    if stop == "inside":
        os._exit(73)
    a.execute("insert or ignore into outbox values (1, 4, 0)")
if stop == "queued":
    os._exit(73)
for event, qty in a.execute("select id, qty from outbox where done=0").fetchall():
    with b:
        fresh = b.execute("insert or ignore into receipt values (?)", (event,))
        if fresh.rowcount or dedup == "off":
            b.execute("update stock set n=n-?", (qty,))
    if stop == "applied":
        os._exit(73)
    with a:
        a.execute("update outbox set done=1 where id=?", (event,))
"""

def trial(stop, dedup):
    with tempfile.TemporaryDirectory() as d:
        a = sqlite3.connect(Path(d, "agent.db"))
        b = sqlite3.connect(Path(d, "tool.db"))
        a.executescript("create table intent(id primary key, action);"
                        "create table outbox(id primary key, qty, done);")
        b.executescript("create table stock(n); insert into stock values(10);"
                        "create table receipt(id primary key);")
        for phase in (stop, "replay", "replay"):
            p = subprocess.run([sys.executable, "-c", worker, phase, dedup], cwd=d)
            assert p.returncode == (73 if phase == stop else 0)
            if phase == stop:
                count = a.execute("select count(*) from intent").fetchone()[0]
                queue = a.execute("select count(*) from outbox where done=0").fetchone()[0]
                before = b.execute("select n from stock").fetchone()[0]
        after = b.execute("select n from stock").fetchone()[0]
        assert a.execute("select done from outbox").fetchall() == [(1,)]
        a.close()
        b.close()
        return count, queue, before, after

for point in ("inside", "queued", "applied"):
    for mode in ("off", "on"):
        print(point, mode, trial(point, mode))
```

```output
inside off (0, 0, 10, 6)
inside on (0, 0, 10, 6)
queued off (1, 1, 10, 6)
queued on (1, 1, 10, 6)
applied off (1, 1, 6, 2)
applied on (1, 1, 6, 6)
```

四个数依次是第一次退出后的意图数、当时未确认事件数、当时的库存和两次重放后的最终库存。重点比较第 3、5 行，发送方看到的前两个数都是 1 和 1，接收方库存却已经不同。

| 中断位置 | 本地看到的事实 | 恢复前工具状态 | 恢复时应做什么 |
| --- | --- | --- | --- |
| inside | 意图与待发记录均未提交 | 仍有 10 件 | 若上游仍持有原委托，可以重提 |
| queued | 意图已提交，事件未确认 | 仍有 10 件 | 发送同一事件，首次扣减 |
| applied | 意图已提交，事件未确认 | 只剩 6 件 | 发送同一事件，返回已存结果 |

第一组特别容易读错。程序有父进程保存原始委托，才能在本地事务回滚后重提。仅靠漏发扫描器，无法恢复一条从未持久化的意图。接入层应在提交成功之后才向用户确认已经接单。执行完成则是更晚的另一个承诺。

{{fig:outbox-stock|每一种故障都有两条回放路径。只有工具已经提交、发送方仍不知情的场景出现分叉。回执与扣减一起提交，最终库存才保留在 6 件。}}

## 为什么只存一个「做过」还不够

把例子稍微复杂化。请求 A 预留 4 件，结果是剩余 6 件。另一个请求 B 预留 1 件，库存变成 5 件。现在 A 的回复丢了，要重试。若回执的语义是「这次操作完成时的余额」，返回当前的 5 件会改变历史。若 A 重试时连数量也改成了 2，直接回放旧结果又向调用方隐瞒了参数冲突。

下面把动作结果与参数保存在同一行，显式获取写事务，再查询业务编号。相同编号和同一数量回放首次结果，编号相同却携带不同数量则拒绝。库存扣减和结果持久化一起提交。

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("create table ledger(k text primary key, qty integer, balance integer);"
                 "create table stock(n integer); insert into stock values(10);")

def reserve(key, qty):
    if type(qty) is not int or qty <= 0:
        raise ValueError("需要正整数")
    with db:
        db.execute("begin immediate")
        row = db.execute("select qty,balance from ledger where k=?", (key,)).fetchone()
        if row is not None:
            return ("回放", row[1]) if row[0] == qty else ("参数冲突", None)
        changed = db.execute("update stock set n=n-? where n>=?", (qty, qty))
        if changed.rowcount == 0:
            return "库存不足", None
        balance = db.execute("select n from stock").fetchone()[0]
        db.execute("insert into ledger values(?,?,?)", (key, qty, balance))
        return "新提交", balance

for key, qty in [("A", 4), ("B", 1), ("A", 4), ("A", 2), ("C", 6)]:
    print(key, qty, reserve(key, qty))
print("最终库存", db.execute("select n from stock").fetchone()[0])
db.close()
```

```output
A 4 ('新提交', 6)
B 1 ('新提交', 5)
A 4 ('回放', 6)
A 2 ('参数冲突', None)
C 6 ('库存不足', None)
最终库存 5
```

这里把库存不足视为一次未提交的尝试，之后补货再重试可能成功。如果业务约定这次拒绝也是终态，就要把拒绝结果同样持久化。两种策略都可实现，必须由工具契约明确选择。`BEGIN IMMEDIATE` 在有其他写者时可能遇到忙错误，生产还要为锁等待设置有限预算，不能在事务里等待模型或慢速网络。

## 让长任务安全地恢复

身份范围至少要能区分授权主体、动作种类、业务对象与已批准的操作编号。工具每次尝试产生的调用编号适合追踪耗时，同一个批准动作的多次尝试则应共享一个稳定的业务编号。两次有意购买相同商品、相同数量，仍然是两次独立操作。直接按内容判断重复会吞掉第二次购买。

接着比较时间范围。可以先在[重放实验]({{base}}/project/replay-key/)里改变退避和保留期，再把边界换算成自己的业务日程。假设任务最多可在七天后恢复，而接收方只保留一天回执。第二天后重新投递，旧操作可能再次看起来像第一次。上线前要求恢复窗口、队列重送窗口与接收方记录保留期相容。超过可证明的范围，先查权威业务账本，必要时让用户复核。

实验没有模拟真实网络、断电、多个并发发送者或跨地域数据库。它能证明两份独立事务之间确实存在不确定窗口，也给出一组可移植的验收条件。换到真实预发布环境，保留同样的三个故障点，检查工具的实际变更次数、原始回执、冲突响应与发送方终态。当外部工具既不能按编号去重也不能查询结果时，超时应进入待核实状态。盲目重试和直接宣告成功都缺少足够证据。
