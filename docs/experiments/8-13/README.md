# 三种小票与两次测量

在仓库根目录使用 Python 3.12 标准库。记录使用 3.12.16。程序以独占方式新建文件，避免覆盖前一份结果。

```sh
D=$(mktemp -d)
python3.12 tools/gradient_book_8_13.py "$D/measurements.json"
python3.12 tools/followup_book_8_13.py "$D/followup.json"
python3.12 tools/make_figs_8_13.py --source "$D/measurements.json" --out "$D/groups.svg"
cmp docs/experiments/8-13/measurements.json "$D/measurements.json"
cmp docs/experiments/8-13/followup.json "$D/followup.json"
cmp content/book/8-13/figs/groups.svg "$D/groups.svg"
```

第一份记录的 python 字段包含补丁版本，跨平台浮点尾数也可能有差异。先比较数值与使用的随机种子。第一次运行考察了 28 种设置。阅读结果后写下 [追加判据](followup.md)，再运行第二个程序。复跑会重用这里公开的种子，不构成新的独立检验。

- measurements.json 的 moments 按组大小枚举计数。update 是三个坐标的期望更新，trace_variance 是三个方差之和，squared_bias 使用部分奖励的精确梯度作参照。mixed 记录两项混合偏导的数值近似。
- replay 枚举 20 张旧票的组成。naive、ips、capped、normalized、direct、dr 分别是直接平均、重要性加权、权重上限 3、自归一化、直接预测和双重稳健估计。ess 为有效样本量。
- trials 中筛选 init 为 rare、mode 为 std、lr 为 0.1。schedule 可取 strict、loose、switch 和 partial。根据 g 区分每组张数。每个 results 有 64 行，path 在第 0、32、64、128、192、256 步分别记录三项概率。对每行的 path[-1][0] 取平均是末步合格率。把前两项相加再平均，得到宽松规则的通过率。
- flat 分别统计前后两段内等分的组数，每段共 128 × 32 / g 组。correct_draws 是各段实际抽到的 A 张数。
- followup.json 分 2 与 16 两种组大小。pairs 中的 gap 是六个记录点合格概率差的绝对值最大值。old 与 new 是改分前后的末步合格概率。summary 按 100 对求汇总，改善次数采用大于 1e-10 的容差。

同一题上独立调三个分数，单步采样，优势停止梯度，使用总体标准差且不加平滑常数。没有多步生成、裁剪、参考策略惩罚、多轮数据复用和共享的神经网络参数。两次实验检验的是这些假设下的更新方向和学习过程，不能据此对完整的语言模型训练方法作排名。
