#!/usr/bin/env python3
"""生成 1.1 线性代数正文里的插图（纯 SVG，颜色全部走 CSS 变量，明暗主题自动适配）。

用法：python tools/make_figs_1_1.py   →  content/book/1-1/figs/*.svg

约定（写作规范里也会用到）：
  - 图只用 book.css 里 `.fig svg .xxx` 定义的类：c0/ca/cb/cw/cp（格子）、ln/lnd/axis（线）、t* （文字）
  - viewBox 宽度统一为 720 或以内；文字用 ≥ 11px
  - 动画：把元素包进 A(i, …)（类名 st、延迟 --i），并给 save(..., anim=True)；进入视口时按 i 依次出现
  - 需要 numpy（cos-hist 用真实随机数生成）：/path/to/python tools/make_figs_1_1.py
"""
from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "content" / "book" / "1-1" / "figs"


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


def A(i, body, cls=""):
    """动画分组：进入视口后第 i 拍出现（延迟 = i × 110ms）"""
    return f'<g class="st{(" " + cls) if cls else ""}" style="--i:{i}">{body}</g>'


def grid(x, y, rows, cols, cw, ch, cls_fn=lambda r, c: "c0", label_fn=None, gap=0, stag=None, lcls="ts"):
    """格子阵列；stag(r, c) 返回整数时，该格参与动画（第几拍出现）"""
    out = []
    for r in range(rows):
        for c in range(cols):
            cx, cy = x + c * (cw + gap), y + r * (ch + gap)
            cell = rect(cx, cy, cw, ch, cls_fn(r, c), rx=2)
            if label_fn and label_fn(r, c) is not None:
                cell += text(cx + cw / 2, cy + ch / 2 + 4.5, str(label_fn(r, c)), lcls, "m")
            i = stag(r, c) if stag else None
            out.append(A(i, cell) if i is not None else cell)
    return "".join(out)


def svg(name: str, w: int, h: int, body: str, title: str, anim: bool = False) -> str:
    defs = "".join(
        f'<marker id="ah-{k}-{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path class="mk-{k}" d="M0 0L10 5L0 10z"/></marker>' for k in "abwi")
    da = ' data-anim="1"' if anim else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"{da} role="img" aria-label="{esc(title)}">'
            f"<defs>{defs}</defs>{body}</svg>\n")


def save(name, w, h, body, title, anim=False):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(svg(name, w, h, body, title, anim), encoding="utf-8")


# ───────────────────────── 1. 阶梯：标量 → 向量 → 矩阵 → 张量 ─────────────────────────
def order_ladder():
    b = []
    cx = [90, 270, 450, 630]
    # 标量
    b.append(A(0, rect(76, 64, 28, 28, "ca") + text(90, 36, "一个数", "td", "m")))
    # 向量
    b.append(A(2, grid(208, 64, 1, 4, 28, 28, lambda r, c: "cb", gap=4) + text(270, 36, "一排数", "td", "m")))
    # 矩阵
    b.append(A(4, grid(397.5, 52, 3, 4, 24, 24, lambda r, c: "cw", gap=3) + text(450, 36, "一张表", "td", "m")))
    # 张量：三层 3×3，从后往前画
    layers = []
    for k in (2, 1, 0):
        gx, gy = 590 + k * 16, 76 - k * 16
        layers.append(f'<rect x="{gx - 3}" y="{gy - 3}" width="72" height="72" rx="3" class="back"/>')
        layers.append(grid(gx, gy, 3, 3, 20, 20, lambda r, c, k=k: "cp" if k == 0 else "c0", gap=3))
    b.append(A(6, "".join(layers) + text(630, 30, "一摞表", "td", "m")))
    names = [("标量 scalar", "阶 0 · shape ()"), ("向量 vector", "阶 1 · shape (4,)"),
             ("矩阵 matrix", "阶 2 · shape (3, 4)"), ("张量 tensor", "阶 3 · shape (3, 3, 3)")]
    for k, (x, (n, s)) in enumerate(zip(cx, names)):
        b.append(A(2 * k, text(x, 168, n, "tb", "m") + text(x, 188, s, "td", "m")))
    for k, (x1, x2) in enumerate(((124, 192), (346, 386), (516, 580))):
        b.append(A(2 * k + 1, line(x1, 78, x2, 78, "ln", "ah-i-order-ladder") + text((x1 + x2) / 2, 68, "+1 个轴", "td ts", "m")))
    save("order-ladder", 720, 206, "".join(b), "从标量到张量：每多一个下标，多一阶", anim=True)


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
    b.append(grid(x0, y0, 2, 3, cw, ch, lambda r, c: "ca" if r == 0 else "cb", lambda r, c: r * 3 + c, stag=lambda r, c: r * 3 + c))
    sy = 150
    b.append(text(x0 + 3 * cw, sy - 14, "物理内存：一维连续（行优先 row-major）", "tb", "m"))
    b.append(grid(x0, sy, 1, 6, cw, ch, lambda r, c: "ca" if c < 3 else "cb", lambda r, c: c, stag=lambda r, c: c))
    for c in range(6):
        b.append(text(x0 + c * cw + cw / 2, sy + ch + 16, f"+{c * 4}B", "td ts", "m"))
    b.append(text(x0 + 3 * cw / 2, sy + ch + 40, "← 第 0 行", "ta ts", "m")); b.append(text(x0 + 9 * cw / 2, sy + ch + 40, "第 1 行 →", "tb ts", "m"))
    tx = 400
    b.append(text(tx, 50, "a.shape   = (2, 3)", "tb")); b.append(text(tx, 74, "a.strides = (12, 4) 字节", "td"))
    b.append(text(tx, 94, "        = (3, 1) 个元素", "td"))
    b.append(text(tx, 134, "a.T.shape   = (3, 2)", "tb")); b.append(text(tx, 158, "a.T.strides = (4, 12) 字节", "td"))
    b.append(text(tx, 182, "同一块内存，只改了「怎么走」", "ta"))
    b.append(text(tx, 206, "→ 转置是 O(1) 的视图，不拷贝数据", "ta"))
    save("memory-layout", 720, 250, "".join(b), "行优先的内存布局与 stride", anim=True)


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
    b.append(grid(98, y0, 3, 4, cw, ch, lambda r, c: "cb" if c == 0 else "cb ghost", lambda r, c: A[r], stag=lambda r, c: c))
    b.append(text(98 + 2 * cw, y0 + 3 * ch + 22, "(3, 4)", "td ts", "m"))
    b.append(text(260, y0 + 48, "+", "tb", "m"))
    b.append(text(272 + 2 * cw, 18, "b", "tb", "m"))
    b.append(grid(272, 26, 1, 4, cw, ch, lambda r, c: "cw", lambda r, c: B[c]))
    b.append(text(272 + 2 * cw, 70, "(1, 4) ↓ 拉伸", "td ts", "m"))
    b.append(grid(272, y0 + 6, 3, 4, cw, ch, lambda r, c: "cw" if r == 0 else "cw ghost", lambda r, c: B[c], stag=lambda r, c: r + 1))
    b.append(text(272 + 2 * cw, y0 + 6 + 3 * ch + 22, "(3, 4)", "td ts", "m"))
    b.append(text(432, y0 + 48, "=", "tb", "m"))
    b.append(grid(452, y0 + 6, 3, 4, cw, ch, lambda r, c: "ca", lambda r, c: A[r] + B[c], stag=lambda r, c: 5 + r))
    b.append(text(452 + 2 * cw, y0 + 6 + 3 * ch + 22, "(3, 4)", "tb ts", "m"))
    b.append(text(320, 218, "规则：shape 从最右边对齐；每个轴要么相等，要么有一方是 1（缺失的轴当作 1）", "td ts", "m"))
    b.append(text(320, 238, "虚线格只是「逻辑上的复制」——NumPy / PyTorch 并不真的拷贝数据", "td ts", "m"))
    save("broadcast", 640, 250, "".join(b), "广播：(3,1) + (1,4) → (3,4)", anim=True)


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
        b[-1:] = [A(i, b[-1] + grid(x, y0, n, n, cs, cs, fn) + text(x + n * cs / 2, y0 + n * cs + 22, f, "td ts", "m")
                   + text(x + n * cs / 2, y0 + n * cs + 42, use, "ta ts", "m"))]
    save("special-matrices", 720, 190, "".join(b), "常见特殊矩阵的形状", anim=True)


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



# ═════════════════════════ 以下是扩写版新增的图 ═════════════════════════

# ───────────────────────── 万物皆数组 ─────────────────────────
def everything_arrays():
    b = []
    # 标量
    b.append(A(0, rect(68, 66, 44, 34, "ca") + text(90, 88, "36.5", "tb ts", "m") + text(90, 56, "体温 °C", "td ts", "m")))
    # 向量
    vals = [("身高", 170), ("体重", 60), ("年龄", 25)]
    v = "".join(rect(180 + k * 48, 66, 44, 34, "cb") + text(202 + k * 48, 88, str(n), "tb ts", "m") + text(202 + k * 48, 56, nm, "td ts", "m")
                for k, (nm, n) in enumerate(vals))
    b.append(A(1, v))
    # 灰度图（加号）
    plus = ["001100", "001100", "111111", "111111", "001100", "001100"]
    g = "".join(f'<rect x="{364 + c * 20}" y="{44 + r * 20}" width="20" height="20" class="px" fill-opacity="{0.9 if plus[r][c] == "1" else 0.06}"/>'
                for r in range(6) for c in range(6))
    b.append(A(2, g + text(424, 34, "像素亮度 0–255", "td ts", "m")))
    # RGB 三层
    lay = []
    for k, cl, nm in ((2, "cr", "R"), (1, "ca", "G"), (0, "cb", "B")):
        gx, gy = 580 + k * 16, 70 - k * 16
        lay.append(f'<rect x="{gx - 2}" y="{gy - 2}" width="68" height="68" rx="3" class="back"/>')
        lay.append(grid(gx, gy, 4, 4, 16, 16, lambda r, c, cl=cl: cl, gap=0))
        lay.append(text(gx + 72, gy + 10, nm, "tb ts channel"))
    b.append(A(3, "".join(lay)))
    # 两行两列，双页阅读时也能看清标注。
    panels = [
        (120, 105, 30, -22, "标量", "体温", "0 阶 · ()"),
        (360, 105, 110, -22, "向量", "一个人的体检数据", "1 阶 · (3,)"),
        (120, 345, -304, 155, "矩阵", "一张灰度图", "2 阶 · (6, 6)"),
        (360, 345, -260, 180, "3 阶张量", "一张彩色图（RGB 三层）", "3 阶 · (3, 4, 4)"),
    ]
    for k, (x, y, dx, dy, n, ex, od) in enumerate(panels):
        b[k] = f'<g transform="translate({dx} {dy})">{b[k]}</g>'
        b.append(A(k, text(x, y, n, "tb", "m") + text(x, y+22, ex, "td ts", "m") + text(x, y+44, od, "ta ts", "m")))
    b.append(A(4, text(240, 423, "再叠一层：一批 32 张彩色图 = 4 阶张量 (32, 3, H, W)", "td ts", "m")))
    b.append(A(4, text(240, 446, "大模型处理文字时也是同样的套路", "td ts", "m")))
    save("everything-arrays", 480, 460, '<g class="array-overview">' + "".join(b) + "</g>", "生活里的数据：数、一排数、一张表、一摞表", anim=True)


# ───────────────────────── 下标：先行后列，从 0 数起 ─────────────────────────
def index_lookup():
    b = []
    x0, y0, cs = 120, 60, 44
    mat = ""
    for j in range(4):
        mat += text(x0 + j * cs + cs / 2, y0 - 10, str(j), "ta ts" if j == 2 else "td ts", "m")
    for r in range(3):
        mat += text(x0 - 12, y0 + r * cs + cs / 2 + 4, str(r), "ta ts" if r == 1 else "td ts", "e")
    mat += grid(x0, y0, 3, 4, cs, cs, lambda r, c: "c0", lambda r, c: r * 4 + c + 1)
    b.append(A(0, mat + text(x0 + 2 * cs, y0 - 30, "列下标 j →", "td ts", "m") + text(46, y0 + 70, "行下标 i ↓", "td ts", "m")))
    hx, hy = x0 + 2 * cs, y0 + cs
    b.append(A(2, rect(hx, hy, cs, cs, "ca") + text(hx + cs / 2, hy + cs / 2 + 5, "7", "tb", "m")
               + f'<rect x="{hx - 3}" y="{hy - 3}" width="{cs + 6}" height="{cs + 6}" rx="4" fill="none" class="ln pulse"/>'))
    b.append(A(3, text(340, 90, "A[1, 2] = 7", "ta") + text(340, 114, "先说「第几行」，再说「第几列」", "td ts")
               + text(340, 134, "Python / NumPy 从 0 开始数 → A[1, 2]", "td ts")
               + text(340, 154, "数学书从 1 开始数 → A₂₃（第 2 行第 3 列）", "td ts")
               + text(340, 182, "⚠ 论文公式 ↔ 代码，下标差 1，看到 off-by-one 别慌", "tw ts")))
    vy = 240
    vec = "".join(text(x0 + j * 40 + 20, vy - 8, str(j), "ta ts" if j == 2 else "td ts", "m") for j in range(4))
    vec += grid(x0, vy, 1, 4, 40, 34, lambda r, c: "ca" if c == 2 else "c0", lambda r, c: ["0.2", "-1.3", "0.7", "0.0"][c])
    b.append(A(4, vec + text(86, vy + 22, "v", "tb", "e") + text(340, vy + 22, "v[2] = 0.7　（一个下标定位一个数）", "ta ts")))
    save("index-lookup", 720, 300, "".join(b), "用下标定位元素：A[1, 2]", anim=True)


# ───────────────────────── 行向量 vs 列向量，内积 vs 外积 ─────────────────────────
def row_col():
    b = []
    b.append(text(150, 28, "同样的三个数：1, 2, 3", "tb", "m"))
    col = grid(70, 52, 3, 1, 44, 34, lambda r, c: "cb", lambda r, c: r + 1)
    b.append(A(0, col + text(92, 176, "列向量", "tb", "m") + text(92, 196, "shape (3, 1)", "td ts", "m")))
    row = grid(170, 52, 1, 3, 44, 34, lambda r, c: "cw", lambda r, c: c + 1)
    b.append(A(1, row + text(236, 108, "行向量", "tb", "m") + text(236, 128, "shape (1, 3)", "td ts", "m")))
    b.append(A(2, text(150, 236, "摆法不同，在矩阵乘法里的角色就不同", "td ts", "m")))
    b.append(line(340, 20, 340, 250, "lnd"))
    # 内积
    b.append(text(520, 28, "行 × 列 = 一个数（内积）", "tb", "m"))
    u = 24
    inner = grid(380, 52, 1, 3, u, u, lambda r, c: "cw", lambda r, c: c + 1, lcls="ts")
    inner += text(470, 70, "×", "tb", "m") + grid(486, 40, 3, 1, u, u, lambda r, c: "cb", lambda r, c: r + 1)
    inner += text(530, 70, "=", "tb", "m") + rect(546, 58, 36, 24, "ca") + text(564, 75, "14", "tb ts", "m")
    inner += text(620, 70, "(1,3)·(3,1) → (1,1)", "td ts")
    b.append(A(3, inner))
    b.append(text(520, 136, "列 × 行 = 一张表（外积）", "tb", "m"))
    outer = grid(380, 158, 3, 1, u, u, lambda r, c: "cb", lambda r, c: r + 1)
    outer += text(420, 194, "×", "tb", "m") + grid(436, 182, 1, 3, u, u, lambda r, c: "cw", lambda r, c: c + 1)
    outer += text(520, 194, "=", "tb", "m") + grid(536, 158, 3, 3, u, u, lambda r, c: "ca", lambda r, c: (r + 1) * (c + 1))
    outer += text(620, 190, "(3,1)·(1,3)", "td ts") + text(620, 208, "→ (3,3)", "td ts")
    b.append(A(5, outer))
    save("row-col", 800, 256, "".join(b), "行向量与列向量：内积与外积", anim=True)


# ───────────────────────── (AB)ᵀ = BᵀAᵀ：用 shape 检验 ─────────────────────────
def product_shapes():
    b = []
    u = 22

    def box(x, y, r, c, cls, lab):
        return rect(x, y, c * u, r * u, cls) + text(x + c * u / 2, y + r * u / 2 + 5, lab, "tb ts", "m")

    b.append(A(0, text(20, 62, "先算 AB", "tb") + box(190, 30, 2, 3, "cb", "A 2×3") + text(270, 58, "×", "tb", "m") + box(290, 20, 3, 4, "cw", "B 3×4")
               + text(396, 58, "=", "tb", "m") + box(416, 30, 2, 4, "ca", "AB 2×4")))
    b.append(A(2, text(20, 170, "转置：BᵀAᵀ", "tb") + box(190, 120, 4, 2, "ca", "(AB)ᵀ") + text(246, 168, "=", "tb", "m")
               + box(266, 120, 4, 3, "cw", "Bᵀ 4×3") + text(348, 168, "×", "tb", "m") + box(366, 130, 3, 2, "cb", "Aᵀ 3×2")
               + text(430, 168, "✓ 内侧 3 = 3，结果 4×2", "ta ts")))
    b.append(A(4, text(20, 270, "顺序不反转：AᵀBᵀ", "tb") + box(190, 230, 3, 2, "cb", "Aᵀ 3×2") + text(246, 268, "×", "tb", "m")
               + box(266, 230, 4, 3, "cw", "Bᵀ 4×3") + text(348, 268, "✗ 内侧 2 ≠ 4，根本乘不了", "tdg ts")))
    b.append(A(5, text(530, 50, "规则：(m×n)·(n×p) → (m×p)", "td ts") + text(530, 70, "内侧的 n 必须相等", "td ts")))
    save("product-shapes", 720, 330, "".join(b), "用 shape 推出 (AB)ᵀ = BᵀAᵀ", anim=True)


# ───────────────────────── 归一化：长度不同的向量，落到同一个圆上 ─────────────────────────
def unit_circle():
    b = []
    ox, oy, k = 250, 150, 52
    b.append(line(ox - 200, oy, ox + 220, oy, "axis", "ah-i-unit-circle") + line(ox, oy + 130, ox, oy - 135, "axis", "ah-i-unit-circle"))
    b.append(f'<circle cx="{ox}" cy="{oy}" r="{k}" fill="none" class="lnd"/>' + text(ox + k + 4, oy + 16, "半径 1 的圆", "td ts"))
    vs = [((3.0, 1.0), "va", "ah-a-unit-circle"), ((-1.2, 2.2), "vb", "ah-b-unit-circle"), ((-2.4, -1.6), "vb2", "ah-w-unit-circle")]
    for n, ((x, y), cl, mk) in enumerate(vs):
        L = math.hypot(x, y)
        tip = (ox + x * k, oy - y * k)
        u = (ox + x / L * k, oy - y / L * k)
        b.append(A(2 * n, line(ox, oy, tip[0], tip[1], cl + " thin", mk) + text(tip[0] + (8 if x > 0 else -8), tip[1] + (18 if y < 0 else -6), f"长度 {L:.2f}", "td ts", "m" if x < 0 else "")))
        b.append(A(2 * n + 1, f'<circle cx="{u[0]:.1f}" cy="{u[1]:.1f}" r="5" class="dotc"/>'
                   + text(u[0] + (10 if x > 0 else -10), u[1] + (16 if y < 0 else -4), "û", "tb ts", "m" if x < 0 else "")))
    b.append(A(6, text(500, 90, "归一化 û = v / ‖v‖", "tb") + text(500, 114, "长短不一的箭头", "td ts") + text(500, 134, "→ 全部落到圆上", "ta ts")
               + text(500, 164, "方向保留，长度变成 1", "td ts") + text(500, 200, "LayerNorm / RMSNorm 做的是同一类事：", "td ts") + text(500, 218, "把向量的「长度」调到稳定范围", "td ts")))
    save("unit-circle", 720, 290, "".join(b), "归一化：保留方向，长度变成 1", anim=True)


# ───────────────────────── 高维随机向量几乎垂直（真实随机数） ─────────────────────────
def cos_hist():
    import numpy as np
    rng = np.random.default_rng(0)
    b = []
    N, bins = 20000, 25
    edges = np.linspace(-1, 1, bins + 1)
    for p, d in enumerate((2, 64, 4096)):
        X = rng.standard_normal((N, d)); Y = rng.standard_normal((N, d))
        cos = (X * Y).sum(1) / np.linalg.norm(X, axis=1) / np.linalg.norm(Y, axis=1)
        cnt, _ = np.histogram(cos, edges)
        x0, base, wmax = 30 + p * 235, 170, 190
        mx = cnt.max()
        bw = wmax / bins
        bars = "".join(f'<rect x="{x0 + i * bw:.1f}" y="{base - c / mx * 110:.1f}" width="{bw - 1:.1f}" height="{c / mx * 110:.1f}" class="{"ca" if abs((edges[i] + edges[i + 1]) / 2) < 0.2 else "cb"}"/>'
                       for i, c in enumerate(cnt))
        axis = line(x0, base, x0 + wmax, base, "axis") + text(x0, base + 16, "-1", "td ts", "m") + text(x0 + wmax / 2, base + 16, "0", "td ts", "m") + text(x0 + wmax, base + 16, "+1", "td ts", "m")
        title = text(x0 + wmax / 2, 34, f"d = {d}", "tb", "m") + text(x0 + wmax / 2, 54, f"std ≈ {cos.std():.3f}", "ta ts", "m")
        b.append(A(p, title + bars + axis))
    b.append(A(3, text(360, 214, "横轴：两个随机向量的余弦相似度（1 = 同向，0 = 垂直，−1 = 反向）；各图纵轴独立缩放", "td ts", "m")
               + text(360, 234, f"每格 20000 对随机高斯向量（numpy seed=0）。d 越大，余弦值越挤向 0：std ≈ 1/√d", "td ts", "m")))
    save("cos-hist", 720, 250, "".join(b), "维度越高，随机向量的夹角越接近 90°", anim=True)


# ───────────────────────── 图像就是矩阵 ─────────────────────────
def digit_matrix():
    b = []
    seven = ["09999990", "00000090", "00000900", "00009000", "00090000", "00090000", "00900000", "00900000"]
    cs = 24
    img = "".join(f'<rect x="{40 + c * cs}" y="{44 + r * cs}" width="{cs}" height="{cs}" class="px" fill-opacity="{0.9 if seven[r][c] == "9" else 0.05}"/>'
                  for r in range(8) for c in range(8))
    b.append(A(0, text(40 + 4 * cs, 28, "视角一：它是一张图", "tb", "m") + img + text(40 + 4 * cs, 262, "人眼看到的：数字 7", "td ts", "m")))
    b.append(A(2, text(330, 156, "同一个东西", "ta", "m") + line(284, 168, 376, 168, "ln", "ah-i-digit-matrix") + line(376, 176, 284, 176, "ln", "ah-i-digit-matrix")))
    num = ""
    for r in range(8):
        for c in range(8):
            v = seven[r][c]
            num += rect(430 + c * cs, 44 + r * cs, cs, cs, "ca" if v == "9" else "c0") + text(430 + c * cs + cs / 2, 44 + r * cs + 16, v, "ts", "m")
    b.append(A(3, text(430 + 4 * cs, 28, "视角二：它是一张 8×8 的数表", "tb", "m") + num + text(430 + 4 * cs, 262, "计算机看到的：矩阵，shape (8, 8)", "td ts", "m")))
    save("digit-matrix", 720, 280, "".join(b), "一张灰度图就是一个矩阵", anim=True)


# ───────────────────────── 神经网络的一层 = 一个矩阵 ─────────────────────────
def linear_layer():
    b = []
    xs = [(90, 50 + 56 * j) for j in range(4)]
    ys = [(330, 78 + 56 * i) for i in range(3)]
    edges = ""
    for j, (xj, yj) in enumerate(xs):
        for i, (xi, yi) in enumerate(ys):
            hl = (i == 1 and j == 2)
            edges += line(xj + 14, yj, xi - 14, yi, "va" if hl else "lnd") if hl else line(xj + 14, yj, xi - 14, yi, "lnd")
    hl_edge = line(xs[2][0] + 14, xs[2][1], ys[1][0] - 14, ys[1][1], "va")
    b.append(A(0, edges))
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="14" class="cb"/>' + text(x, y + 4, f"x{j + 1}", "ts", "m") for j, (x, y) in enumerate(xs))
    nodes += "".join(f'<circle cx="{x}" cy="{y}" r="14" class="cw"/>' + text(x, y + 4, f"y{i + 1}", "ts", "m") for i, (x, y) in enumerate(ys))
    b.append(A(1, nodes + text(90, 20, "输入 x（4 个数）", "tb ts", "m") + text(330, 20, "输出 y（3 个数）", "tb ts", "m")))
    b.append(A(3, hl_edge + text(215, 128, "W₂₃", "ta", "m")))
    mx, my, cs = 470, 80, 40
    mat = "".join(text(mx + j * cs + cs / 2, my - 8, f"x{j + 1}", "td ts", "m") for j in range(4))
    mat += "".join(text(mx - 8, my + i * cs + cs / 2 + 4, f"y{i + 1}", "td ts", "e") for i in range(3))
    mat += grid(mx, my, 3, 4, cs, cs, lambda r, c: "ca" if (r == 1 and c == 2) else "c0", lambda r, c: f"W{r + 1}{c + 1}")
    b.append(A(2, mat + text(mx + 2 * cs, my + 3 * cs + 24, "权重矩阵 W，shape (3, 4)", "tb ts", "m")))
    b.append(A(4, text(mx + 2 * cs, my + 3 * cs + 50, "每一条连线 = W 的一个元素", "ta ts", "m")
               + text(mx + 2 * cs, my + 3 * cs + 72, "yᵢ = Σⱼ Wᵢⱼ·xⱼ + bᵢ", "tb ts", "m")))
    save("linear-layer", 720, 290, "".join(b), "神经网络的一层 = 一个权重矩阵", anim=True)


# ───────────────────────── 一个 Transformer 里的 shape 流水线 ─────────────────────────
def transformer_shapes():
    b = []
    bw, bh, gap, x0 = 150, 56, 36, 6

    def box(i, row, title, shape, cls):
        x, y = x0 + i * (bw + gap), 24 + row * 150
        return rect(x, y, bw, bh, cls) + text(x + bw / 2, y + 22, title, "tb ts", "m") + text(x + bw / 2, y + 42, shape, "ts", "m")

    def arr(i, row, label):
        x, y = x0 + i * (bw + gap) + bw, 24 + row * 150 + bh / 2
        return line(x + 2, y, x + gap - 4, y, "ln", "ah-i-transformer-shapes") + text(x + gap / 2, y - 8, label, "td ts", "m")

    r1 = [("token id", "(B, T)", "c0"), ("隐藏状态", "(B, T, D)", "ca"), ("多头 Q / K / V", "(B, H, T, D/H)", "cp"), ("注意力分数", "(B, H, T, T)", "cw")]
    for i, (t, sh, cl) in enumerate(r1):
        b.append(A(2 * i, box(i, 0, t, sh, cl)))
    for i, lab in enumerate(["查表", "拆头", "Q·Kᵀ"]):
        b.append(A(2 * i + 1, arr(i, 0, lab)))
    r2 = [("加权求和", "(B, H, T, D/H)", "cp"), ("合并头", "(B, T, D)", "ca"), ("…× L 层…", "(B, T, D)", "ca"), ("logits", "(B, T, V)", "cb")]
    for i, (t, sh, cl) in enumerate(r2):
        b.append(A(8 + 2 * i, box(i, 1, t, sh, cl)))
    for i, lab in enumerate(["合并", "MLP", "投影"]):
        b.append(A(9 + 2 * i, arr(i, 1, lab)))
    ex = x0 + 3 * (bw + gap) + bw / 2
    b.append(A(7, f'<polyline points="{ex},{24 + bh} {ex},{24 + 75} {x0 + bw / 2},{24 + 75} {x0 + bw / 2},{24 + 150}" fill="none" class="ln" marker-end="url(#ah-i-transformer-shapes)"/>'
               + text((ex + x0 + bw / 2) / 2, 24 + 68, "softmax(分数) · V", "td ts", "m")))
    b.append(A(16, text(360, 252, "B = batch　T = 序列长度　D = hidden　H = 头数　V = 词表大小　—— 记住这五个字母，就能读懂大部分张量", "td ts", "m")))
    save("transformer-shapes", 720, 270, "".join(b), "Transformer 里的 shape 流水线", anim=True)


# ───────────────────────── reshape ≠ transpose ─────────────────────────
def reshape_vs_transpose():
    b = []
    cs = 38

    def mat(x, y, rows, cols, f):
        return grid(x, y, rows, cols, cs, cs, lambda r, c: "cb" if f(r, c) < 3 else "cw", lambda r, c: f(r, c))

    b.append(A(0, text(40 + 1.5 * cs, 40, "a（2 行 3 列）", "tb", "m") + mat(40, 56, 2, 3, lambda r, c: r * 3 + c) + text(40 + 1.5 * cs, 156, "蓝 = 原第 0 行　黄 = 原第 1 行", "td ts", "m")))
    b.append(A(2, text(300 + cs, 40, "a.reshape(3, 2)", "tb", "m") + mat(300, 56, 3, 2, lambda r, c: r * 2 + c) + text(300 + cs, 190, "按「读数顺序」重新分行", "ta ts", "m")
               + text(300 + cs, 210, "蓝黄混在同一行", "td ts", "m")))
    b.append(A(1, line(180, 94, 290, 94, "ln", "ah-i-reshape-vs-transpose")))
    b.append(A(4, text(540 + cs, 40, "a.T", "tb", "m") + mat(540, 56, 3, 2, lambda r, c: c * 3 + r) + text(540 + cs, 190, "行列互换", "ta ts", "m") + text(540 + cs, 210, "每个新行 = 一个原来的列", "td ts", "m")))
    b.append(A(3, line(180, 118, 530, 118, "lnd")))
    b.append(A(5, text(360, 252, "数据都是 0–5，shape 都是 (3, 2)，内容却不同 —— 别把 reshape 当转置用", "tw ts", "m")))
    save("reshape-vs-transpose", 720, 270, "".join(b), "reshape 与转置的区别", anim=True)


# ───────────────────────── 多头：把 D 个特征分给 H 个头 ─────────────────────────
def split_heads():
    b = []
    cs = 26
    hc = ["cb", "cw", "ca", "cp"]
    b.append(A(0, text(30 + 4 * cs, 34, "x：(T, D) = (3, 8)", "tb", "m") + grid(30, 50, 3, 8, cs, cs, lambda r, c: hc[c // 2], lambda r, c: f"{r}{c}")
               + text(30 + 4 * cs, 156, "每 2 列属于同一个头（D/H = 2）", "td ts", "m")))
    b.append(A(1, line(250, 90, 330, 90, "ln", "ah-i-split-heads") + text(290, 80, "reshape", "td ts", "m") + text(290, 110, "+ transpose", "td ts", "m")))
    for h in range(4):
        x = 350 + h * 88
        b.append(A(2 + h, text(x + cs, 34, f"head {h}", "tb ts", "m") + grid(x, 50, 3, 2, cs, cs, lambda r, c, h=h: hc[h], lambda r, c, h=h: f"{r}{2 * h + c}")))
    b.append(A(6, text(500, 156, "(H, T, D/H) = (4, 3, 2)", "tb ts", "m")))
    b.append(A(7, text(360, 210, "每个头只看自己那 2 列特征，互不干扰 → 4 个头可以并行计算", "ta ts", "m")
               + text(360, 232, "标注 rc：第 r 个 token 的第 c 个特征", "td ts", "m")))
    save("split-heads", 720, 250, "".join(b), "多头注意力：把隐藏维度拆成 H 份", anim=True)


# ───────────────────────── 因果掩码 = 广播加法 ─────────────────────────
def causal_mask():
    b = []
    cs = 38
    S = [[2, 1, 0, 3], [1, 3, 2, 0], [0, 2, 3, 1], [3, 0, 1, 2]]
    NEG = "−∞"
    b.append(A(0, text(30 + 2 * cs, 30, "分数 S（T, T）", "tb", "m") + grid(30, 44, 4, 4, cs, cs, lambda r, c: "cb", lambda r, c: S[r][c])))
    b.append(A(1, text(212, 44 + 2 * cs + 5, "+", "tb", "m")))
    b.append(A(2, text(250 + 2 * cs, 30, "掩码 M（T, T）", "tb", "m") + grid(250, 44, 4, 4, cs, cs, lambda r, c: "cr" if c > r else "c0", lambda r, c: NEG if c > r else 0)))
    b.append(A(3, text(432, 44 + 2 * cs + 5, "=", "tb", "m")))
    b.append(A(4, text(470 + 2 * cs, 30, "S + M", "tb", "m") + grid(470, 44, 4, 4, cs, cs, lambda r, c: "cr" if c > r else "ca", lambda r, c: NEG if c > r else S[r][c])))
    b.append(A(5, text(360, 238, "−∞ 经过 softmax 变成 0：第 i 个位置永远看不到 j > i 的未来", "ta ts", "m")))
    b.append(A(6, text(360, 260, "真实形状 (B, H, T, T) + (T, T)：同一张 M 被广播给所有 batch 和所有头", "td ts", "m")))
    save("causal-mask", 720, 280, "".join(b), "因果掩码：分数矩阵加上上三角 −∞", anim=True)


# ───────────────────────── 稀疏模式 ─────────────────────────
def sparse_patterns():
    b = []
    n, cs = 8, 20
    moe = [(1, 5), (0, 3), (2, 6), (1, 7), (4, 5), (0, 2), (3, 6), (5, 7)]
    pats = [
        ("因果注意力", lambda r, c: c <= r, "ca"),
        ("滑动窗口注意力（窗口 3）", lambda r, c: 0 <= r - c < 3, "cb"),
        ("MoE 路由（每个 token 选 2/8 个专家）", lambda r, c: c in moe[r], "cw"),
    ]
    for p, (name, f, cl) in enumerate(pats):
        x0 = 30 + p * 235
        nz = sum(f(r, c) for r in range(n) for c in range(n))
        b.append(A(p, text(x0 + n * cs / 2, 28, name, "tb ts", "m") + grid(x0, 40, n, n, cs, cs, lambda r, c, f=f, cl=cl: cl if f(r, c) else "c0")
                   + text(x0 + n * cs / 2, 40 + n * cs + 22, f"非零 {nz} / 64", "td ts", "m")))
    b.append(A(3, text(360, 262, "稀疏 = 绝大多数是 0。认出稀疏结构，就能跳过无用的计算（FlashAttention、MoE 都靠它）", "ta ts", "m")))
    save("sparse-patterns", 720, 282, "".join(b), "大模型里常见的稀疏矩阵", anim=True)


# ───────────────────────── 张量并行：按列切 vs 按行切 ─────────────────────────
def tensor_parallel():
    b = []

    def blk(x, y, w, h, cls, lab=""):
        return rect(x, y, w, h, cls, rx=2) + (text(x + w / 2, y + h / 2 + 5, lab, "tb ts", "m") if lab else "")

    # 按列切
    y = 50
    top = text(30, 30, "① 按列切 W：各卡独立算，结果拼起来", "tb")
    top += blk(30, y, 60, 75, "ca", "X") + text(105, y + 42, "×", "tb", "m")
    top += blk(120, y, 60, 75, "cb", "W₀ (GPU0)") + blk(180, y, 60, 75, "cw", "W₁ (GPU1)") + text(255, y + 42, "=", "tb", "m")
    top += blk(270, y, 60, 75, "cb", "Y₀") + blk(330, y, 60, 75, "cw", "Y₁") + text(430, y + 34, "拼接 concat", "ta ts") + text(430, y + 54, "无需通信", "td ts")
    b.append(A(0, top))
    y2 = 190
    bot = text(30, 170, "② 按行切 W：各卡算「部分和」，再相加", "tb")
    bot += blk(30, y2, 30, 75, "cb", "X₀") + blk(60, y2, 30, 75, "cw", "X₁") + text(105, y2 + 42, "×", "tb", "m")
    bot += blk(120, y2, 120, 38, "cb", "W₀ (GPU0)") + blk(120, y2 + 38, 120, 37, "cw", "W₁ (GPU1)") + text(255, y2 + 42, "=", "tb", "m")
    bot += blk(270, y2, 90, 75, "cb", "Y₀") + text(373, y2 + 42, "+", "tb", "m") + blk(386, y2, 90, 75, "cw", "Y₁") + text(490, y2 + 42, "=", "tb", "m")
    bot += blk(504, y2, 90, 75, "ca", "Y") + text(610, y2 + 34, "求和", "ta ts") + text(610, y2 + 54, "all-reduce", "td ts")
    b.append(A(2, bot))
    b.append(A(4, text(360, 296, "颜色 = 哪张 GPU。两种切法的结果，都和不切完全一样（分块矩阵乘法）", "td ts", "m")))
    save("tensor-parallel", 720, 316, "".join(b), "张量并行：按列切与按行切", anim=True)


if __name__ == "__main__":
    for fn in (order_ladder, vector_geometry, matrix_two_views, tensor_shape, memory_layout, broadcast, special_matrices, block_matrix,
               everything_arrays, index_lookup, row_col, product_shapes, unit_circle, cos_hist, digit_matrix, linear_layer,
               transformer_shapes, reshape_vs_transpose, split_heads, causal_mask, sparse_patterns, tensor_parallel):
        fn()
    print("figs →", OUT)
