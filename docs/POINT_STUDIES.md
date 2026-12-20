# 知识点图解与分层练习

## 怎样读

每个二级标题下先讲概念，再给一幅可单独引用的编号图。可以遮住正文试着读图，先解释一处标注，再算一次结果，最后改变题设检查结论何时失效。每道题可单独展开答案。打印版直接显示三档解答。

- [状态如何保留历史](https://xhongduo-tech.github.io/book/14-2/s1/#n08)从两条不同记录得到相同读数，推到有限精度的必要容量。
- [重读旧卡](https://xhongduo-tech.github.io/book/14-5/s1/#equal-reads)把训练步数、读卡预算与样本覆盖拆成不同实验。[逐次结果](experiments/14-5/replay.json)
- [双倍积分](https://xhongduo-tech.github.io/book/14-7/s2/#score-readout)保留相同输出层，交叉更换损失和交卷规则。[训练记录](experiments/14-7/expect.json)
- [辅助线与证明](https://xhongduo-tech.github.io/book/14-6/s1/#n05)把几何构造与验证拆开。上一小节另有[可执行的 Lean 定理](experiments/14-6/Cap.lean)。

## 怎样增修

正文 `content/book/章号/节号.md` 与同名 `.study` 文件配套。按大纲顺序为每个二级标题的 `nNN` 锚点写一组四行纯文本。组间空一行。示例中的每一步都有具体输入，读者可以复算。

```text
n01|flow|从十页开始，每天读剩余页数的一半。第二天若不能撕开一页，需要先约定怎样取整。|开始~十页|第一天后~五页|第二天计划~读两页半
第一天读了多少页？|十的一半是五页。
第二天若向下取整读整页，读完还剩多少页？|五的一半向下取整为二，剩三页。
一直向下取整能读完吗？|剩一页时每天读零页。可以改成每次至少读一页，并在读完时停止。
```

图注要交代读图顺序、单位和适用条件。图项用 `标签~数值或解释`，每幅图二至五项。三行问答按基础、应用、进阶排列。字段内不用竖线或换行。实测、假设和推导分别标明。实测数字保留对应的题目、分母、来源及可复算材料。不要把同一题的重复测量当作独立新题。

| 图种 | 录入方式 |
|---|---|
| flow、compare | 顺序步骤或并列选择 |
| fork、merge | 首项分流或末项汇合 |
| bars、counts | 非负数值或命中数与总数，如 `9/20` |
| matrix、bits | 矩阵逗号分列、斜线分行。位图用斜线分隔符号、指数和小数位 |
| ranges、plane | 半开区间或二维向量，两个数之间用英文逗号 |
| chart | 首项为横纵轴名称，此后每项按 `曲线名~x,y/x,y` 给出坐标。用感叹号前缀标注关键点 |
| regions、triangle | 特定几何构图，参见第 1.1.2 和 14.6.1 节的源文件 |

## 检查与发布

```sh
python tools/audit_manuscript.py
python tools/audit_studies.py --complete
python tools/verify_notes.py content/book/*/*.md
python tools/build.py --check
python tools/build.py
python tools/make_pdf.py
```

正文示例需要对应小节中的 Python 依赖。PDF 需要 Chrome 和 `requirements-pdf.txt`。构建检查覆盖大纲与锚点、重复配图、缺失答案、站内链接及打印完整性。数字含义、题设歧义、图中因果关系与资料是否仍然适用需要另行审读。
