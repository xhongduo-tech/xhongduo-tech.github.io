#!/usr/bin/env python3
"""生成 1.1 线性代数笔记里的插图（纯 SVG，颜色全部走 CSS 变量，明暗主题自动适配）。

用法：python tools/make_figs_1_1.py   →  content/notes/1-1/figs/*.svg

约定（写作规范里也会用到）：
  - 图只用 book.css 里 `.fig svg .xxx` 定义的类：c0/ca/cb/cw/cp（格子）、ln/lnd/axis（线）、t* （文字）
  - viewBox 宽度统一为 720 或以内；文字用 ≥ 11px
"""
from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "content" / "notes" / "1-1" / "figs"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, cls="", anchor=""):
    c = (cls + (" tc" if anchor == "m" else " te" if anchor == "e" else "")).strip()
    return f'<text x="{x}" y="{y}"' + (f' class="{c}"' if c else "") + f">{esc(s)}</text>"


def rect(x, y, w, h, cls="c0", rx=3):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"/>'


def line(x1, y1, x2, y2, cls="ln", marker=""):
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"{m}/>'


def grid(x, y, rows, cols, cw, ch, cls_fn=lambda r, c: "c0", label_fn=None, gap=0):
    out = []
    for r in range(rows):
        for c in range(cols):
            cx, cy = x + c * (cw + gap), y + r * (ch + gap)
            out.append(rect(cx, cy, cw, ch, cls_fn(r, c), rx=2))
            if label_fn and label_fn(r, c) is not None:
                out.append(text(cx + cw / 2, cy + ch / 2 + 4.5, str(label_fn(r, c)), "ts", "m"))
    return "".join(out)


def svg(name: str, w: int, h: int, body: str, title: str) -> str:
    defs = "".join(
        f'<marker id="ah-{k}-{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path class="mk-{k}" d="M0 0L10 5L0 10z"/></marker>' for k in "abwi")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">'
            f"<defs>{defs}</defs>{body}</svg>\n")


def save(name, w, h, body, title):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(svg(name, w, h, body, title), encoding="utf-8")


# ───────────────────────── 1. 阶梯：标量 → 向量 → 矩阵 → 张量 ─────────────────────────
def order_ladder():
    b = []
    cx = [90, 270, 450, 630]
    # 标量
    b.append(rect(76, 64, 28, 28, "ca"))
    # 向量
    b.append(grid(208, 64, 1, 4, 28, 28, lambda r, c: "cb", gap=4))
    # 矩阵
    b.append(grid(397.5, 52, 3, 4, 24, 24, lambda r, c: "cw", gap=3))
    # 张量：三层 3×3，从后往前画
    for k in (2, 1, 0):
        gx, gy = 590 + k * 16, 76 - k * 16
        b.append(f'<rect x="{gx - 3}" y="{gy - 3}" width="72" height="72" rx="3" class="back"/>')
        b.append(grid(gx, gy, 3, 3, 20, 20, lambda r, c, k=k: "cp" if k == 0 else "c0", gap=3))
    names = [("标量 scalar", "阶 0 · shape ()"), ("向量 vector", "阶 1 · shape (4,)"),
             ("矩阵 matrix", "阶 2 · shape (3, 4)"), ("张量 tensor", "阶 3 · shape (3, 3, 3)")]
    for x, (n, s) in zip(cx, names):
        b.append(text(x, 168, n, "tb", "m"))
        b.append(text(x, 188, s, "td", "m"))
    b.append(text(90, 36, "一个数", "td", "m")); b.append(text(270, 36, "一排数", "td", "m"))
    b.append(text(450, 36, "一张表", "td", "m")); b.append(text(630, 30, "一摞表", "td", "m"))
    for x1, x2 in ((124, 192), (346, 386), (516, 580)):
        b.append(line(x1, 78, x2, 78, "ln", "ah-i-order-ladder"))
        b.append(text((x1 + x2) / 2, 68, "+1 个轴", "td ts", "m"))
    save("order-ladder", 720, 206, "".join(b), "从标量到张量：每多一个下标，多一阶")


# ───────────────────────── 2. 向量的几何意义 ─────────────────────────
def vector_geometry():
    ox, oy, s = 70, 240, 50
    b = [line(ox, oy, ox + 5.4 * s, oy, "axis", "ah-i-vector-geometry"), line(ox, oy, ox, oy - 4.4 * s, "axis", "ah-i-vector-geometry")]
    for k in range(1, 6):
        b.append(line(ox + k * s, oy - 3, ox + k * s, oy + 3, "axis")); b.append(text(ox + k * s, oy + 18, str(k), "td ts", "m"))
    for k in range(1, 5):
        b.append(line(ox - 3, oy - k * s, ox + 3, oy - k * s, "axis")); b.append(text(ox - 10, oy - k * s + 4, str(k), "td ts", "e"))
    ex, ey = ox + 3 * s, oy - 2 * s
    b.append(line(ex, ey, ex, oy, "lnd")); b.append(line(ex, ey, ox, ey, "lnd"))
    b.append(text(ex, oy + 18, "3", "ta", "m")); b.append(text(ox - 10, ey + 4, "2", "ta", "e"))
    ang = math.atan2(2, 3)
    ux, uy = ox + 0.832 * s, oy - 0.5547 * s
    b.append(line(ox, oy, ex, ey, "va", "ah-a-vector-geometry"))
    b.append(line(ox, oy, ux, uy, "vb", "ah-b-vector-geometry"))
    r = 46
    b.append(f'<path d="M{ox + r} {oy} A{r} {r} 0 0 0 {ox + r * math.cos(ang):.1f} {oy - r * math.sin(ang):.1f}" class="ln"/>')
    b.append(text(ox + 58, oy - 10, "θ", "tb"))
    b.append(text(ex + 10, ey - 6, "v = (3, 2)", "ta"))
    b.append(text(ux + 4, uy + 22, "û", "tb"))
    # 说明
    b.append(text(400, 70, "长度（L2 范数）", "tb"))
    b.append(text(400, 92, "‖v‖ = √(3² + 2²) = √13 ≈ 3.61", "td"))
    b.append(text(400, 132, "方向（单位向量）", "tb"))
    b.append(text(400, 154, "û = v / ‖v‖ ≈ (0.83, 0.55)", "td"))
    b.append(text(400, 194, "夹角 θ = arctan(2/3) ≈ 33.7°", "td"))
    save("vector-geometry", 640, 270, "".join(b), "二维向量 v=(3,2) 的长度与方向")


# ───────────────────────── 3. 矩阵的两种视角 ─────────────────────────
def matrix_two_views():
    b = []
    b.append(text(170, 28, "视角一：数据表", "tb", "m"))
    b.append(text(170, 48, "每行一个样本，每列一个特征", "td ts", "m"))
    x0, y0, cw, ch = 80, 112, 84, 36
    for j, hname in enumerate(["身高 cm", "体重 kg"]):
        b.append(text(x0 + j * cw + cw / 2, y0 - 8, hname, "td ts", "m"))
    data = [[170, 60], [160, 52], [182, 75]]
    b.append(grid(x0, y0, 3, 2, cw, ch, lambda r, c: "cb" if c == 0 else "cw", lambda r, c: data[r][c]))
    for i in range(3):
        b.append(text(x0 - 8, y0 + i * ch + ch / 2 + 4, f"样本{i + 1}", "td ts", "e"))
    b.append(text(170, 250, "X ∈ ℝ³ˣ²   shape (3, 2)", "tb", "m"))
    b.append(line(340, 30, 340, 262, "lnd"))
    ox, oy, s = 400, 232, 60
    b.append(text(540, 28, "视角二：线性映射 A = [[2, 1], [0, 1.5]]", "tb", "m"))
    b.append(text(540, 48, "把平面上的点搬到别处", "td ts", "m"))
    b.append(line(ox, oy, ox + 3.8 * s, oy, "axis", "ah-i-matrix-two-views")); b.append(line(ox, oy, ox, oy - 2.1 * s, "axis", "ah-i-matrix-two-views"))
    P = lambda x, y: (ox + x * s, oy - y * s)
    sq = [P(0, 0), P(1, 0), P(1, 1), P(0, 1)]
    par = [P(0, 0), P(2, 0), P(3, 1.5), P(1, 1.5)]
    b.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in par)}" class="cw" opacity=".5"/>')
    b.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in sq)}" class="cb" opacity=".6"/>')
    e1, e2, a1, a2 = P(1, 0), P(0, 1), P(2, 0), P(1, 1.5)
    b.append(line(ox, oy, *e1, "vb", "ah-b-matrix-two-views")); b.append(line(ox, oy, *e2, "vb2", "ah-w-matrix-two-views"))
    b.append(line(ox, oy, *a1, "va", "ah-a-matrix-two-views")); b.append(line(ox, oy, *a2, "va", "ah-a-matrix-two-views"))
    b.append(text(e1[0], e1[1] + 17, "e₁", "tb", "m")); b.append(text(e2[0] - 8, e2[1] + 4, "e₂", "tb", "e"))
    b.append(text(a1[0] + 18, a1[1] + 17, "Ae₁=(2,0)", "ta ts", "m")); b.append(text(a2[0], a2[1] - 10, "Ae₂=(1,1.5)", "ta ts", "m"))
    b.append(text(ox + 2.1 * s, oy - 0.55 * s, "面积 ×3", "td ts", "m"))
    b.append(text(540, 262, "A 的第 j 列 = e_j 被搬到的位置", "tb ts", "m"))
    save("matrix-two-views", 720, 276, "".join(b), "矩阵的两种视角：数据表与线性映射")


# ───────────────────────── 4. 张量 (B, T, D) ─────────────────────────
def tensor_shape():
    b = []
    fx, fy, fw, fh = 70, 110, 240, 120
    dx, dy = 22, -16
    for k in (2, 1, 0):
        x, y = fx + k * dx, fy + k * dy
        b.append(rect(x, y, fw, fh, "c0" if k else "cb", rx=2))
        if k == 0:
            for c in range(1, 8):
                b.append(line(x + c * fw / 8, y, x + c * fw / 8, y + fh, "lnd"))
            for r in range(1, 5):
                b.append(line(x, y + r * fh / 5, x + fw, y + r * fh / 5, "lnd"))
    ry = fy + fh / 5 * 2
    b.append(rect(fx, ry, fw, fh / 5, "ca", rx=0))
    b.append(line(fx + fw, ry + fh / 10, fx + fw + 2 * dx + 22, ry + fh / 10, "lnd"))
    b.append(text(fx + fw + 2 * dx + 28, ry + fh / 10 - 2, "一行 = 一个 token", "ta ts"))
    b.append(text(fx + fw + 2 * dx + 28, ry + fh / 10 + 14, "的 D 维特征向量", "ta ts"))
    b.append(text(fx + fw / 2, fy + fh + 26, "D（hidden）→", "tb", "m"))
    b.append(f'<text x="{fx - 20}" y="{fy + fh / 2}" class="tb tc" transform="rotate(-90 {fx - 20} {fy + fh / 2})">T（seq）↓</text>')
    b.append(text(fx + fw + 2 * dx + 8, fy + 2 * dy - 4, "B（batch）↗", "tb"))
    b.append(text(500, 100, "shape = (B, T, D)", "tb"))
    b.append(text(500, 124, "= (3, 5, 8)", "td"))
    b.append(text(500, 154, "共 3 × 5 × 8 = 120 个数", "td"))
    b.append(text(500, 184, "读法：最后一个轴是特征，", "td ts"))
    b.append(text(500, 202, "倒数第二个轴是位置。", "td ts"))
    save("tensor-shape", 720, 260, "".join(b), "三阶张量 (batch, seq, hidden)")


# ───────────────────────── 5. 内存布局与 stride ─────────────────────────
def memory_layout():
    b = []
    x0, y0, cw, ch = 40, 40, 48, 36
    b.append(text(x0 + 3 * cw / 2, 26, "逻辑视图 a（2 行 3 列）", "tb", "m"))
    b.append(grid(x0, y0, 2, 3, cw, ch, lambda r, c: "ca" if r == 0 else "cb", lambda r, c: r * 3 + c))
    sy = 150
    b.append(text(x0 + 3 * cw, sy - 14, "物理内存：一维连续（行优先 row-major）", "tb", "m"))
    b.append(grid(x0, sy, 1, 6, cw, ch, lambda r, c: "ca" if c < 3 else "cb", lambda r, c: c))
    for c in range(6):
        b.append(text(x0 + c * cw + cw / 2, sy + ch + 16, f"+{c * 4}B", "td ts", "m"))
    b.append(text(x0 + 3 * cw / 2, sy + ch + 40, "← 第 0 行", "ta ts", "m")); b.append(text(x0 + 9 * cw / 2, sy + ch + 40, "第 1 行 →", "tb ts", "m"))
    tx = 400
    b.append(text(tx, 50, "a.shape   = (2, 3)", "tb")); b.append(text(tx, 74, "a.strides = (12, 4) 字节", "td"))
    b.append(text(tx, 94, "        = (3, 1) 个元素", "td"))
    b.append(text(tx, 134, "a.T.shape   = (3, 2)", "tb")); b.append(text(tx, 158, "a.T.strides = (4, 12) 字节", "td"))
    b.append(text(tx, 182, "同一块内存，只改了「怎么走」", "ta"))
    b.append(text(tx, 206, "→ 转置是 O(1) 的视图，不拷贝数据", "ta"))
    save("memory-layout", 720, 250, "".join(b), "行优先的内存布局与 stride")


# ───────────────────────── 6. 广播 ─────────────────────────
def broadcast():
    b = []
    cw, ch = 34, 28
    A, B = [10, 20, 30], [1, 2, 3, 4]
    y0 = 78
    b.append(text(41, 62, "a", "tb", "m"))
    b.append(grid(24, y0, 3, 1, cw, ch, lambda r, c: "cb", lambda r, c: A[r]))
    b.append(text(41, y0 + 3 * ch + 22, "(3, 1)", "td ts", "m"))
    b.append(line(68, y0 + 42, 92, y0 + 42, "ln", "ah-i-broadcast")); b.append(text(80, y0 + 62, "拉伸", "td ts", "m"))
    b.append(grid(98, y0, 3, 4, cw, ch, lambda r, c: "cb" if c == 0 else "cb ghost", lambda r, c: A[r]))
    b.append(text(98 + 2 * cw, y0 + 3 * ch + 22, "(3, 4)", "td ts", "m"))
    b.append(text(260, y0 + 48, "+", "tb", "m"))
    b.append(text(272 + 2 * cw, 18, "b", "tb", "m"))
    b.append(grid(272, 26, 1, 4, cw, ch, lambda r, c: "cw", lambda r, c: B[c]))
    b.append(text(272 + 2 * cw, 70, "(1, 4) ↓ 拉伸", "td ts", "m"))
    b.append(grid(272, y0 + 6, 3, 4, cw, ch, lambda r, c: "cw" if r == 0 else "cw ghost", lambda r, c: B[c]))
    b.append(text(272 + 2 * cw, y0 + 6 + 3 * ch + 22, "(3, 4)", "td ts", "m"))
    b.append(text(432, y0 + 48, "=", "tb", "m"))
    b.append(grid(452, y0 + 6, 3, 4, cw, ch, lambda r, c: "ca", lambda r, c: A[r] + B[c]))
    b.append(text(452 + 2 * cw, y0 + 6 + 3 * ch + 22, "(3, 4)", "tb ts", "m"))
    b.append(text(320, 218, "规则：shape 从最右边对齐；每个轴要么相等，要么有一方是 1（缺失的轴当作 1）", "td ts", "m"))
    b.append(text(320, 238, "虚线格只是「逻辑上的复制」——NumPy / PyTorch 并不真的拷贝数据", "td ts", "m"))
    save("broadcast", 640, 250, "".join(b), "广播：(3,1) + (1,4) → (3,4)")


# ───────────────────────── 7. 特殊矩阵 ─────────────────────────
def special_matrices():
    b = []
    n, cs, y0 = 4, 22, 58
    specs = [
        ("单位矩阵 I", "AI = IA = A", "什么也不做", lambda r, c: "ca" if r == c else "c0"),
        ("对角矩阵", "diag(d₁…d₄)", "逐维缩放", lambda r, c: "cb" if r == c else "c0"),
        ("对称矩阵", "A = Aᵀ", "协方差 / XXᵀ",
         lambda r, c: "c0 ghost" if r == c else ["cb", "cw", "cp"][{(0, 1): 0, (2, 3): 0, (0, 2): 1, (1, 3): 1, (0, 3): 2, (1, 2): 2}[(min(r, c), max(r, c))]]),
        ("下三角矩阵", "上三角全为 0", "因果 mask", lambda r, c: "ca" if c <= r else "c0"),
        ("置换矩阵", "每行每列一个 1", "重排行 / 列", lambda r, c: "cp" if (r, c) in {(0, 1), (1, 3), (2, 0), (3, 2)} else "c0"),
    ]
    for i, (name, f, use, fn) in enumerate(specs):
        x = 20 + i * 140
        b.append(text(x + n * cs / 2, 38, name, "tb ts", "m"))
        b.append(grid(x, y0, n, n, cs, cs, fn))
        b.append(text(x + n * cs / 2, y0 + n * cs + 22, f, "td ts", "m"))
        b.append(text(x + n * cs / 2, y0 + n * cs + 42, use, "ta ts", "m"))
    save("special-matrices", 720, 190, "".join(b), "常见特殊矩阵的形状")


# ───────────────────────── 8. 分块矩阵 ─────────────────────────
def block_matrix():
    b = []
    cs = 20

    def blocks(x, y, names, classes):
        out = []
        for i in range(2):
            for j in range(2):
                out.append(rect(x + j * 2 * cs, y + i * 2 * cs, 2 * cs, 2 * cs, classes[i * 2 + j], rx=2))
                out.append(text(x + j * 2 * cs + cs, y + i * 2 * cs + cs + 5, names[i * 2 + j], "tb ts", "m"))
        return "".join(out)

    y = 60
    b.append(text(80, 40, "A  (4×4)", "tb", "m"))
    b.append(blocks(40, y, ["A₁₁", "A₁₂", "A₂₁", "A₂₂"], ["ca", "cb", "cw", "cp"]))
    b.append(text(140, y + 46, "×", "tb", "m"))
    b.append(text(220, 40, "B  (4×4)", "tb", "m"))
    b.append(blocks(180, y, ["B₁₁", "B₁₂", "B₂₁", "B₂₂"], ["ca", "cb", "cw", "cp"]))
    b.append(text(280, y + 46, "=", "tb", "m"))
    b.append(text(360, 40, "C  (4×4)", "tb", "m"))
    b.append(blocks(320, y, ["C₁₁", "C₁₂", "C₂₁", "C₂₂"], ["ca", "c0", "c0", "c0"]))
    fx = 440
    b.append(text(fx, 56, "把每个块当成「一个数」来乘：", "tb ts"))
    for k, s in enumerate(["C₁₁ = A₁₁B₁₁ + A₁₂B₂₁", "C₁₂ = A₁₁B₁₂ + A₁₂B₂₂", "C₂₁ = A₂₁B₁₁ + A₂₂B₂₁", "C₂₂ = A₂₁B₁₂ + A₂₂B₂₂"]):
        b.append(text(fx, 88 + k * 26, s, "ta" if k == 0 else "td"))
    b.append(text(fx, 202, "前提：相乘的两个块 shape 要对得上", "td ts"))
    b.append(text(210, 170, "切法不同，结果相同；这正是张量并行的数学基础", "td ts", "m"))
    save("block-matrix", 720, 220, "".join(b), "分块矩阵乘法")


if __name__ == "__main__":
    for fn in (order_ladder, vector_geometry, matrix_two_views, tensor_shape, memory_layout, broadcast, special_matrices, block_matrix):
        fn()
    print("figs →", OUT)
