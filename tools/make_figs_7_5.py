"""python3.12 tools/make_figs_7_5.py
为 7.5 章模拟同步 GPipe 和 1F1B。每拍每段至多一个任务，前后向都用一拍。
跨段的依赖最早下一拍可用。未计通信、重计算或优化器更新。
"""
from collections import deque
from pathlib import Path


def schedule(p, m, kind):
    assert p > 0 and m > 0 and kind in {"GPipe", "1F1B"}
    queue = []
    for i in range(p):
        if kind == "GPipe":
            tasks = [("F", n) for n in range(1, m+1)] + [("B", n) for n in range(m, 0, -1)]
        else:
            warm = min(m, p-1-i)
            tasks = [("F", n) for n in range(1, warm+1)]
            for n in range(1, m-warm+1):
                tasks.extend([("F", n+warm), ("B", n)])
            tasks += [("B", n) for n in range(m-warm+1, m+1)]
        queue.append(deque(tasks))
    done = set()
    rows = [[] for _ in range(p)]
    live = [0]*p
    peak = [0]*p
    while any(queue):
        ready = set()
        for i, q in enumerate(queue):
            rows[i].append("·")
            if not q:
                continue
            op, n = q[0]
            if op == "F":
                if i and (i-1, "F", n) not in done:
                    continue
                live[i] += 1
                peak[i] = max(peak[i], live[i])
            else:
                if i+1 < p and (i+1, "B", n) not in done:
                    continue
                assert (i, "F", n) in done
                live[i] -= 1
            rows[i][-1] = op+str(n)
            ready.add((i, *q.popleft()))
        assert ready, "incompatible ordering"
        done.update(ready)
    assert len(done) == p*2*m and not any(live)
    return rows, peak


def draw(examples):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 410" style="min-width:0" '
           'role="img" aria-label="两段流水线处理四个微批。GPipe 与 1F1B 都用十拍，甲段同时保留的激活分别最多四份与两份。">']

    def text(x,y,s,size=29):
        out.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:{size}px">{s}</text>')

    for i in range(10):
        text(104+65*i, 35, i+1, 26)
    text(34,35,"拍",26)
    for j, (kind, rows, peak) in enumerate(examples):
        top = 95+j*185
        text(135,top-18,kind)
        text(503,top-18,f"最多保留    甲 {peak[0]} 份    乙 {peak[1]} 份",27)
        for r, row in enumerate(rows):
            y = top+60*r
            text(34,y+36,"甲乙"[r])
            for t, label in enumerate(row):
                shade = {"F":"cb", "B":"cw", "·":"c0"}[label[0]]
                x = 104+65*t
                out.append(f'<rect x="{x-30}" y="{y}" width="60" height="53" rx="6" class="{shade}"/>')
                text(x,y+36,label)
    out.append("</svg>")
    folder = Path(__file__).resolve().parents[1]/"content/book/7-5/figs"
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"timeline.svg").write_text("\n".join(out)+"\n",encoding="utf-8")


if __name__ == "__main__":
    examples = []
    for p in (1,2,4,8):
        for m in (1,2,4,8,16):
            for kind in ("GPipe","1F1B"):
                rows, peak = schedule(p,m,kind)
                slots = len(rows[0])
                assert slots == 2*(m+p-1)
                assert peak == ([m]*p if kind=="GPipe" else [min(p-i,m) for i in range(p)])
                if p==2 and m==4:
                    examples.append((kind,rows,peak))
                    print(kind,"每段峰值份数",peak,"额外工时比",(slots-2*m)/(2*m),
                          "空闲占比",(slots-2*m)/slots)
                    for row in rows:
                        print(*row)
    draw(examples)
