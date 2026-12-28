"""Small, build-time arithmetic checks for the worked examples in close readings."""
import ast
import math
import operator
import re

from papers import ROOT

CALCULATIONS = ROOT / "content/reading-math.psv"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: math.pow}


def calculate(node):
    """Only numbers, arithmetic, sqrt and natural log. Never execute a manuscript."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -calculate(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](calculate(node.left), calculate(node.right))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("sqrt", "log") and len(node.args) == 1 and not node.keywords):
        function = math.sqrt if node.func.id == "sqrt" else math.log
        return function(calculate(node.args[0]))
    raise ValueError("只允许四则运算、幂、平方根和自然对数")


def attach_math(reviews):
    index = {r["slug"]: r for r in reviews}
    seen = set()
    for n, line in enumerate(CALCULATIONS.read_text(encoding="utf-8").splitlines(), 1):
        try:
            slug, label, formula, expected = (part.strip() for part in line.split("|"))
            review = index[slug]
            if not label or (slug, label) in seen:
                raise ValueError("复算名为空或重复")
            seen.add((slug, label))
            if not re.fullmatch(r"-?\d+(?:\.\d+)?", expected) or len(formula) > 180:
                raise ValueError("需要十进制结果和简短算式")
            amount = calculate(ast.parse(formula, mode="eval").body)
            precision = len(expected.partition(".")[2])
            actual = f"{amount:.{precision}f}"
            if not math.isfinite(amount) or actual != expected:
                raise ValueError(f"复算结果 {actual} 与稿件 {expected} 不符")
            body = (review["overview_text"] + " " + review["answer"]).replace("−", "-")
            if not re.search(r"(?<![0-9.-])" + re.escape(expected) + r"(?![0-9.])", body):
                raise ValueError(f"未在稿件中找到复算结果 {expected}")
            review.setdefault("calculations", []).append(dict(
                label=label, formula=formula, result=expected,
                approx=not math.isclose(amount, float(expected), rel_tol=1e-12, abs_tol=1e-14)))
        except (ArithmeticError, SyntaxError, ValueError, KeyError) as err:
            raise ValueError(f"{CALCULATIONS}:{n} {err}") from err
