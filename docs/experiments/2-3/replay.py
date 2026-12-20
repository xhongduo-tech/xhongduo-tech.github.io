"""本地重放实验。父进程只检查账本，提交者各用自己的连接。"""

import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from threading import Barrier


def submit(path, batch, amount, *, gate=None, stop=None):
    with closing(sqlite3.connect(path, timeout=10)) as db:
        if gate:
            gate.wait(timeout=10)
        with db:
            db.execute(
                "insert into batches values ('A', ?, ?) "
                "on conflict(shop, batch) do nothing", (batch, amount)
            )
            saved, = db.execute(
                "select amount from batches where shop='A' and batch=?", (batch,)
            ).fetchone()
            if saved != amount:
                raise ValueError("同一批次的数量不同")
            if stop == "before":
                os._exit(71)  # 只在子进程内模拟意外退出，跳过上下文管理器
        if stop == "after":
            os._exit(72)
        return saved


def snapshot(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("select batch,amount from batches order by batch").fetchall()


def test(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("create table batches (shop text not null, batch integer not null,"
                   "amount integer not null, primary key(shop,batch))")
    for stop, code, expected in [("before", 71, []), ("after", 72, [(7, 20)])]:
        result = run([sys.executable, __file__, str(path), stop], timeout=20)
        assert result.returncode == code
        rows = snapshot(path)
        assert rows == expected
        print(stop, rows)
    assert submit(path, 7, 20) == 20
    try:
        submit(path, 7, 21)
    except ValueError as exc:
        print(exc)
    else:
        raise AssertionError("漏报冲突")
    gate = Barrier(8)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(submit, path, b, 20, gate=gate) for b in [8, 9] * 4]
        replies = [task.result() for task in tasks]
    rows = snapshot(path)
    assert replies == [20] * 8
    assert rows == [(7, 20), (8, 20), (9, 20)]
    print(len(replies), "次成功回执", rows, "合计", sum(a for _, a in rows))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as work:
            test(Path(work) / "ledger.db")
    elif len(sys.argv) == 3 and sys.argv[2] in {"before", "after"}:
        submit(sys.argv[1], 7, 20, stop=sys.argv[2])
    else:
        raise SystemExit("请直接运行 replay.py，无需参数")
