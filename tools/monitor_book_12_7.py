"""固定试验、反复查看与随时有效界的越界概率。动态规划枚举，不抽样。"""
from collections import defaultdict
from fractions import Fraction
from math import comb


def boundary(t, mode):
    if mode == "fixed" and t != 100:
        return t + 1
    if mode == "martingale":
        # L_t=(1.4)^w (0.6)^(t-w) >= 20
        return next((w for w in range(t + 1) if 7**w * 3**(t-w) >= 20 * 5**t), t+1)
    count = 0
    for w in range(t, -1, -1):
        count += comb(t, w)
        if 20 * count > 2**t:
            return w+1
    raise AssertionError


def ever(mode, win):
    # 只传播尚未越界的质量，第一次越界便移出。
    active = {0: Fraction(1)}
    for t in range(1, 101):
        cutoff = boundary(t, mode)
        nxt = defaultdict(Fraction)
        for w, mass in active.items():
            for dw, prob in [(1, win), (0, 1-win)]:
                if w + dw < cutoff:
                    nxt[w+dw] += mass * prob
        active = nxt
    return 1 - sum(active.values())


if __name__ == "__main__":
    for mode in ("fixed", "peek", "martingale"):
        null = ever(mode, Fraction(1,2))
        power = ever(mode, Fraction(7,10))
        print(mode, f"{float(null):.6f}", f"{float(power):.6f}")
        assert (null > Fraction(1,20)) == (mode == "peek")
