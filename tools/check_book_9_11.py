"""9.11.4 只重放 DeepInfer 指定提交的两个纯算术函数，无需设备或权重。"""
import ast
import hashlib
from pathlib import Path
import sys

EXPECTED = "c2baaa408c7a8782bad16ea7dbd2d762f9f320cd722afc78b3668306e9a04e61"
source = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(source).hexdigest() != EXPECTED:
    raise ValueError("请使用书中锁定的 plot_pareto.py")
tree = ast.parse(source)
tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ("decode_tau", "decode_axes")]
ns = {}
exec(compile(tree, "plot_pareto.py", "exec", optimize=0), ns)
point = dict(nextn=3, cp=1, decode_avg_sps=20, decode_num_requests=16, mtp_varlen=False)
for a in (1., .75, .5, 0.):
    tau = ns["decode_tau"]([point], a)
    xs, ys, _ = ns["decode_axes"]([point], tau)
    assert xs[0] == 20 * (1 + 3 * a) and ys[0] == 16 * xs[0]
    print(a, tau, xs[0], ys[0])
try:
    ns["decode_tau"]([dict(point, mtp_varlen=True)], .75)
except AssertionError:
    print("变长核验拒绝重复折算")
else:
    raise RuntimeError("变长核验检查失效")
