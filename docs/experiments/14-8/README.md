# 14.8 遮住题面后，选择还会变吗

[实测记录](rotation.json)与[下一轮提案](proposal.pdf)分开。前者使用十道旧题。后者计划改用三十道新题，尚未执行。提案由 [HTML 源文件](proposal.html) 用 Chrome 打印为两页 A4，启用背景图形、关闭页眉页脚、缩放 100%。

沿用 [14.6 的全部命题和策略](../../../tools/prove_book_14_6.py)、同一版 Lean 4.37.1、Python 3.12、Qwen2.5-Coder-0.5B-Instruct Q4_K_M 和 llama.cpp b13368。复跑细节及模型文件标识见 [14.6 说明](../14-6/README.md)。

```sh
d=$(mktemp -d)
python3.12 tools/rotation_book_14_8.py "$(command -v lean)" "$d/replay.json" --replay docs/experiments/14-8/rotation.json
```

重放只需要本地 Lean，无需模型。按 14.6 的说明启动本机服务后，也可用新路径重新生成。

```sh
d=$(mktemp -d)
python3.12 tools/rotation_book_14_8.py "$(command -v lean)" "$d/new.json"
```

[实验脚本](../../../tools/rotation_book_14_8.py)依次对十道题各做十次循环左移。行号字母固定为 A 至 J，每个策略各在每个位置出现一次。模型每次只答一个字母，温度 0，种子 17。full 给出 Lean 命题，blank 将命题部分替换为 [hidden]。同一题同一排列的两次请求按题号与位移之和的奇偶性交替先后。评分始终使用原命题。

rows 中 id 从 1 开始，shift 从 0 开始。label 是模型选择的显示字母，tactic 是该行策略在原始清单里的字母，ok 是是否通过。checks 按题号与原始策略存 Lean 输出，同一组合只检查一次。两组都是 100 个 B。于是恰好覆盖了十道题和十条策略的所有配对，每组 24 次通过。比较 full 与 blank 时整对保留，两者都通过 24、都未通过 76，没有不一致的配对。重新生成和重放均已独立执行，记录与仓库版本一致。

这是对一组固定题目的描述。不同位移不能充当独立新题，同一字母与固定位置绑定，没有控制提示长度差异。不要据此推断其他模型、提示或自由书写证明时的表现。
