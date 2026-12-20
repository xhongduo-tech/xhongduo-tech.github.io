---
part: 1
title: 数学基础
subtitle: 线代、微积分、概率统计、信息论、优化 —— 只学读懂大模型论文所需的那部分，但要学扎实
---
## 1.1 线性代数 {pace=11}
> goal: 能拆解线性层与注意力的矩阵运算，推算输入输出的形状与参数量。
> verified: 2026-12-20
> src: [Deep Learning，第 2 章](https://www.deeplearningbook.org/contents/linear_algebra.html) · [NumPy 广播规则](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [NumPy 最小二乘](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) · [NumPy SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) · [PyTorch Linear](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) · [LoRA](https://arxiv.org/abs/2106.09685) · [PEFT 的缩放配置](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora) · [随机投影](https://scikit-learn.org/stable/modules/random_projection.html) · [K-FAC](https://arxiv.org/abs/1503.05671) · [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) · [NumPy 步长](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html) · [PyTorch 步长](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.stride.html) · [张量视图](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.view.html) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [LayerNorm](https://docs.pytorch.org/docs/main/generated/torch.nn.LayerNorm.html) · [RMSNorm](https://docs.pytorch.org/docs/main/generated/torch.nn.RMSNorm.html)
> lab: 用四本书核对注意力分数，再为一张 8 × 8 的灰度图构造奇异值分解，比较不同秩的重建误差与存储量。最后检验单条线性规则能否只改变 D 的分数。
### 从四本书认识向量、矩阵和张量
- 标量、向量、矩阵、张量的定义与阶（order）
- 行向量与列向量、转置
- 向量的几何意义：方向与长度
- 矩阵的两种视角：数据表 vs 线性映射
- 张量的维度与 shape 记法（batch, seq, hidden）
- 广播（broadcasting）规则的代数含义
- 特殊矩阵：零、单位、对角、对称、三角、置换、稀疏
- 分块矩阵与分块运算
### 用点积给书打分
- 向量加法与数乘
- 点积（内积）的代数与几何定义
- 点积与余弦相似度的关系
- 向量范数：L1、L2、L∞、Lp 与 L0 非零计数
- 范数的单位球形状与稀疏性直觉
- 向量投影与正交分解
- 外积与秩一矩阵
- 叉积（了解即可）
- Hadamard 积（逐元素乘）与其在 gating 中的作用
### 从八个点积到矩阵乘法
- 矩阵加法、数乘
- 矩阵乘法的定义与三种理解（行·列、列组合、外积之和）
- 矩阵乘法不满足交换律，满足结合律
- 矩阵乘法的计算复杂度 O(mnk)
- 转置的性质 (AB)^T = B^T A^T
- 矩阵的迹（trace）及其循环性质
- 行列式的几何意义（体积缩放）与计算
- 矩阵的逆、伪逆（Moore–Penrose）
- 矩阵求逆的数值问题：为何很少显式求逆
- Frobenius 范数、谱范数、核范数
- 矩阵函数：矩阵指数、矩阵幂
### 线性方程组与空间
- 线性方程组的矩阵形式 Ax = b
- 高斯消元与 LU 分解
- 线性相关与线性无关
- 向量空间、子空间、基与维数
- 列空间、行空间、零空间、左零空间（四个基本子空间）
- 秩（rank）与秩–零度定理
- 满秩、低秩、欠定与超定系统
- 最小二乘解与法方程
- 正交与正交补、正交矩阵
- Gram–Schmidt 与 QR 分解
- 仿射空间与超平面
### 特征分解与 SVD
- 特征值与特征向量的定义与几何意义
- 特征多项式与特征值的求解
- 对角化与相似矩阵
- 对称矩阵的谱定理：实特征值与正交特征向量
- 正定、半正定矩阵及其判定
- 二次型与其几何图像（椭球）
- Cholesky 分解
- 奇异值分解（SVD）的定义与几何含义
- SVD 与特征分解的关系 ~15
- 截断 SVD 与最佳低秩逼近（Eckart–Young 定理） ~20
- 主成分分析（PCA）的线性代数推导 ~20
- 条件数（condition number）与数值稳定性
- 幂迭代法求最大特征值
- 谱半径与矩阵幂的收敛
### 与深度学习的联系
- 全连接层 y = Wx + b 的矩阵含义
- 参数量 = 输入维 × 输出维 + 偏置，心算练习
- Batch 矩阵乘法 bmm 与 einsum 记法 ~15
- 区分 Gram 矩阵 QQᵀ 与交叉内积矩阵 QKᵀ
- 低秩分解与 LoRA 的数学基础
- 余弦检索中的零向量、极小范数与归一化顺序
- 单位向量上的欧氏距离与内积排序为什么等价
- 权重矩阵的奇异值谱与训练动态
- 正交初始化为何有助于深层网络
- 雅可比矩阵与海森矩阵的形状
- 张量分解（CP / Tucker）简介
- 随机投影与 Johnson–Lindenstrauss 引理
- Kronecker 积与其在二阶优化中的用途

## 1.2 微积分与矩阵微分 {pace=11}
> goal: 从一张评分单推导出调整方向，能沿计算图手推线性层和分类损失的梯度，区分方向正确与步长合适。
> verified: 2026-12-19
> src: [Deep Learning，数值计算](https://www.deeplearningbook.org/contents/numerical.html) · [Boyd 与 Vandenberghe，凸优化](https://web.stanford.edu/~boyd/cvxbook/) · [LayerNorm](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LayerNorm.html) · [gradcheck](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.gradcheck.gradcheck.html) · [概率流 ODE](https://arxiv.org/abs/2011.13456) · [Neural ODE](https://arxiv.org/abs/1806.07366) · [自动微分综述](https://arxiv.org/abs/1502.05767) · [PyTorch 函数变换](https://docs.pytorch.org/docs/2.16/func.api.html) · [激活检查点](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html)
> lab: 用一次点击推导 softmax 和交叉熵的联合梯度，改变候选书，用有限差分复核。再为两张评分单写出反向传播，检查分值总和固定时能否照搬更新方向。
### 一元微积分，每张图该加几分
- 函数、极限与连续
- 导数的定义与几何意义
- 常见函数的导数（幂、指数、对数、三角）
- 链式法则
- 乘积法则与商法则
- 高阶导数与曲率
- 泰勒展开及其一阶、二阶近似
- 微分中值定理（直觉）
- 积分与微积分基本定理
- 常用积分技巧：换元与分部
- 反常积分与高斯积分
- sigmoid、tanh、softplus 的导数推导
### 多元微积分，两张评分单如何同时改好
- 偏导数
- 梯度：最陡上升方向 ~15
- 方向导数
- 全微分与线性近似
- 多元链式法则
- 雅可比矩阵（Jacobian）
- 海森矩阵（Hessian）与二阶泰勒展开 ~15
- 极值、鞍点与二阶判别
- 凸函数与海森半正定
- 拉格朗日乘子法 ~15
- KKT 条件
- 多重积分与变量替换（Jacobian 行列式）
### 矩阵微积分，从一次点击推回每项分值
- 标量对向量求导：分子布局与分母布局
- 向量对向量求导（Jacobian）
- 标量对矩阵求导
- 常用结论：d(x^T A x)/dx 等
- 迹技巧：用 tr 与 d 推导矩阵导数 ~20
- 逐元素函数的导数：diag(f')
- softmax 的雅可比矩阵 ~15
- 交叉熵 + softmax 的联合梯度 p − y
- LayerNorm 的梯度推导 ~25
- 线性层、卷积层的反向公式
- 注意力层反向传播的矩阵形式 ~25
- 梯度检验：有限差分与相对误差
### 微分方程，多问几次速度能走得更准吗（进阶）
- 常微分方程（ODE）基础
- 欧拉法与龙格–库塔法
- 梯度流：梯度下降的连续极限
- 随机微分方程（SDE）直觉
- 布朗运动与 Itô 公式（了解即可）
- Fokker–Planck 方程（了解即可）
- 概率流 ODE 与扩散模型的联系
- Neural ODE 简介
### 自动微分，让计算图把反馈送回每一项
- 数值微分、符号微分与自动微分的区别
- 前向模式 AD 与对偶数
- 反向模式 AD 与计算图
- 为何深度学习用反向模式：输出标量、输入高维
- 计算图的拓扑排序与梯度累积
- 内存–计算权衡：检查点（checkpointing）
- JVP 与 VJP 概念
- 高阶导数与 Hessian–向量积

## 1.3 概率论 {pace=11}
> goal: 从一次展示区分联合概率和条件概率，能在点击记录与逐词生成中应用链式法则，说明改变采样和展示策略会怎样改变观测结果。
> lab: 对一百张展示单做放回抽样，模拟大数定律与中心极限定理，估计十二维积分并降低方差，再比较两种排序规则的长期点击率。
> verified: 2026-12-19
> src: [概率、统计与随机过程](https://www.probabilitycourse.com/) · [贝叶斯公式](https://www.probabilitycourse.com/chapter1/1_4_3_bayes_rule.php) · [条件独立](https://www.probabilitycourse.com/chapter1/1_4_4_conditional_independence.php) · [Gumbel-max 综述](https://arxiv.org/abs/2110.01515) · [Hoeffding 界](https://cs229.stanford.edu/notes_archive/cs229-notes-all/hoeffding.pdf) · [随机变量收敛](https://www.probabilitycourse.com/chapter7/7_2_0_convergence_of_random_variables.php) · [NumPy 随机数](https://numpy.org/doc/stable/reference/random/generator.html) · [重参数化](https://arxiv.org/abs/1312.6114) · [Gumbel-Softmax](https://arxiv.org/abs/1611.01144) · [核采样](https://arxiv.org/abs/1904.09751) · [Sobol 序列](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html) · [马尔可夫链](https://www.probabilitycourse.com/chapter11/11_2_6_stationary_and_limiting_distributions.php) · [高斯过程回归](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
### 条件概率，同一叠展示单为什么有三个分母
- 样本空间、事件、概率公理
- 条件概率与乘法公式
- 全概率公式
- 贝叶斯公式及其在分类中的应用 ~15
- 独立与条件独立
- 排列组合与二项系数
- 概率链式法则：p(x1..xn) = ∏ p(xi | x<i) ~15
- 联合分布、边缘分布与条件分布
### 随机变量与分布，数次数还是等时间
- 离散与连续随机变量
- 概率质量函数 PMF、概率密度函数 PDF、累积分布函数 CDF
- 伯努利分布与二项分布
- 类别分布（Categorical）与多项分布
- 泊松分布
- 几何分布
- 均匀分布
- 正态（高斯）分布与标准化
- 多元高斯分布与协方差矩阵 ~20
- 指数分布与 Gamma 分布
- Beta 分布与 Dirichlet 分布
- 拉普拉斯分布、Cauchy 分布、重尾分布
- 对数正态分布
- 混合分布与高斯混合模型（GMM）
- 指数族分布的统一形式 ~20
- Gumbel 分布与 Gumbel-max 技巧
### 期望、方差与矩，平均相同为何更容易落空
- 期望的定义与线性性
- 方差、标准差与协方差
- 相关系数
- 方差分解（全方差公式）
- 高阶矩：偏度与峰度
- 矩母函数与特征函数
- 条件期望
- Jensen 不等式 ~15
- 期望的无意识统计学家法则（LOTUS）
### 极限定理与不等式，点击率降了六个百分点
- Markov 不等式与 Chebyshev 不等式
- Chernoff / Hoeffding 界
- 大数定律（弱 / 强）
- 中心极限定理
- 依概率收敛与几乎处处收敛
- 集中不等式与高维概率直觉
- 高维球体与「测度集中」现象 ~15
- 联合界（union bound）
### 采样与蒙特卡洛，用一万次抽样算十二维积分
- 伪随机数生成
- 逆变换采样
- 拒绝采样
- 重要性采样与方差
- 蒙特卡洛积分与收敛率 O(1/√N)
- 马尔可夫链与平稳分布
- Metropolis–Hastings 与 Gibbs 采样
- 重参数化技巧（reparameterization trick） ~15
- Gumbel-softmax 与可微离散采样
- 从类别分布采样：温度、top-k、top-p 的概率解释 ~15
- 低方差估计器与控制变量
- 分层采样与准蒙特卡洛
### 随机过程，让书架记住上一次点击
- 马尔可夫性质与马尔可夫链
- 转移矩阵与 n 步转移
- 平稳分布与遍历性
- 隐马尔可夫模型（HMM）直觉
- 随机游走
- 泊松过程
- 高斯过程简介
- 马尔可夫决策过程的概率基础

## 1.4 统计学与推断 {pace=11}
> goal: 看懂两组比例为什么会翻转，选择与抽样方式相符的检验，区分预测、因果和新数据上的保证。
> lab: 将 200 道题按题号配对，重抽一万次估计分差区间，做 McNemar 精确检验。再用 600 条书店记录比较模型，设计一次独立的随机试验。
> verified: 2026-12-19
> src: [分位数的约定](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html) · [核密度估计](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html) · [分类数据与分层](https://online.stat.psu.edu/stat504/Lesson05) · [Wilson 区间](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · [极大似然估计](https://www.statlect.com/fundamentals-of-statistics/maximum-likelihood) · [EM 推导](https://cs229.stanford.edu/summer2022/cs229-notes8.pdf) · [变分推断与 ELBO](https://arxiv.org/abs/1601.00670) · [配对重抽](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) · [McNemar 精确检验](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) · [Wilcoxon 符号秩](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) · [控制 FDR](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html) · [两比例样本量](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.samplesize_proportions_2indep_onetail.html) · [广义线性模型](https://www.statsmodels.org/stable/glm.html) · [统计学习导论](https://www.statlearning.com/) · [Rademacher 复杂度](https://www.jmlr.org/papers/v3/bartlett02a.html) · [双下降](https://arxiv.org/abs/1812.11118) · [梯度下降的隐式偏好](https://arxiv.org/abs/1710.10345) · [随机标签实验](https://arxiv.org/abs/1611.03530)
### 描述统计，两行都上升，总数为何下降
- 均值、中位数、众数
- 分位数与箱线图
- 方差、标准差与偏差
- 直方图与核密度估计
- 相关性与因果性的区别
- 辛普森悖论
- 异常值检测与鲁棒统计
### 参数估计，50 次展示能告诉我们多少
- 点估计与区间估计
- 极大似然估计（MLE）的定义与性质 ~20
- MLE 例：高斯、伯努利、类别分布的闭式解
- 交叉熵损失即负对数似然
- 最大后验估计（MAP）与正则化的联系 ~15
- 贝叶斯估计与共轭先验
- 估计量的偏差–方差
- Fisher 信息与 Cramér–Rao 界
- EM 算法的推导与应用 ~25
- 变分推断与 ELBO（先预习，后续在生成模型中深入） ~20
### 假设检验，多答对一道就该换助手吗
- 零假设、备择假设、p 值
- 第一类 / 第二类错误与功效
- t 检验与配对 t 检验
- 卡方检验
- 非参数检验：Wilcoxon、McNemar
- 多重比较与 Bonferroni / FDR 校正
- 置信区间的正确解读
- Bootstrap 与置换检验 ~15
- A/B 测试与样本量估计
- 评测中的统计显著性：为什么提升 0.5 个百分点不一定是真的 ~15
### 回归与分类的统计视角，把位置写进预测
- 线性回归的最小二乘与高斯噪声假设
- 岭回归与 Lasso 的贝叶斯解释
- 逻辑回归与广义线性模型
- 偏差–方差分解 ~15
- 过拟合与欠拟合的统计解释
- 交叉验证
- 信息准则：AIC / BIC
- 经验风险最小化（ERM）与泛化界 ~15
### 统计学习理论，无限多阈值能做出多少种判断（选读）
- PAC 学习框架
- VC 维
- Rademacher 复杂度
- 双下降（double descent）现象 ~20
- 过参数化与隐式正则化
- 神经网络泛化之谜

## 1.5 信息论 {pace=12}
> goal: 从八次借还记录算出前一个字值多少信息，区分预测准确率、交叉熵与困惑度，再用一段二进制码还原原文。
> lab: 训练二元语言模型，比较字符熵、条件熵和测试困惑度，实作算术编码和前缀解码。打乱同样八个字，重算账单。
> verified: 2026-12-19
> src: [信息论课程与讲义](https://web.stanford.edu/class/ee276/) · [熵与链式法则](https://web.stanford.edu/class/ee276/files/lectures/lecture2.pdf) · [计算最优传输](https://arxiv.org/abs/1803.00567) · [最大均值差异](https://www.jmlr.org/papers/v13/gretton12a.html) · [滑窗与困惑度](https://huggingface.co/docs/transformers/perplexity) · [香农的猜字实验](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf) · [用语言模型做压缩](https://arxiv.org/abs/2309.10668) · [最小描述长度](https://homepages.cwi.nl/~pdg/book/book.html) · [互信息估计与下界](https://arxiv.org/abs/1905.06922) · [信息瓶颈](https://arxiv.org/abs/physics/0004057) · [前缀码与霍夫曼编码](https://web.stanford.edu/class/ee376a/files/2017-18/lecture_6.pdf) · [子词 BPE](https://aclanthology.org/P16-1162/)
### 熵与互信息，前一个字值多少提示
- 信息量（自信息）与「惊讶度」
- 香农熵的定义与单位（bit / nat）
- 熵的性质：非负、最大熵为均匀分布
- 联合熵与条件熵
- 互信息 I(X;Y) 及其对称性
- 数据处理不等式
- 微分熵与连续变量
- 最大熵原理与指数族
### 交叉熵和散度，猜对同样多为何要多付
- 交叉熵 H(p, q) 的定义 ~15
- KL 散度的定义与非对称性 ~15
- 前向 KL 与反向 KL：覆盖与集中出现的条件 ~20
- Jensen–Shannon 散度
- f-散度家族
- Wasserstein 距离与最优传输简介
- 最大均值差异（MMD）
- 交叉熵 = 熵 + KL，为何最小化交叉熵等价于最小化 KL
- Gibbs 不等式
### 从困惑度到压缩，七位怎样传八个字
- 困惑度（perplexity）= exp(交叉熵) ~15
- bits per character / bits per byte 与跨 tokenizer 比较 ~15
- 语言的熵率与香农实验
- 压缩与预测的等价：语言模型即压缩器 ~20
- 算术编码与 LLM 压缩
- Zipf 定律与长尾
- 最小描述长度（MDL）原则
- 互信息与对比学习（InfoNCE 界） ~20
- 信息瓶颈理论简介
- 噪声信道与率失真（了解）
### 前缀码，消息没发完能先读出一条吗
- 前缀码与 Kraft 不等式
- 霍夫曼编码
- 哈夫曼树与 BPE 的类比（压缩视角看分词）
- 纠错码的直觉（了解）

## 1.6 优化理论 {pace=12}
> goal: 用一次借还柜校准说明最优性的条件，手推更新，判断批量、学习率、梯度合并和裁剪次序会怎样改变结果。
> lab: 在同一张二维非凸损失表上实跑 GD、Momentum、RMSProp、Adam 各 24 步并绘制路径，再用两家分店找出梯度方向翻转的原因。
> verified: 2026-12-19
> src: [凸优化教材](https://web.stanford.edu/~boyd/cvxbook/) · [近端算法](https://web.stanford.edu/~boyd/papers/prox_algs.html) · [机器学习系统中的优化](https://www.cs.cornell.edu/courses/cs4787/2019sp/) · [深度学习优化](https://www.deeplearningbook.org/contents/optimization.html) · [线性缩放及预热](https://arxiv.org/abs/1706.02677) · [Adam](https://arxiv.org/abs/1412.6980) · [AdamW](https://arxiv.org/abs/1711.05101) · [Lion](https://arxiv.org/abs/2302.06675) · [Adafactor](https://arxiv.org/abs/1804.04235) · [Sophia](https://arxiv.org/abs/2305.14342) · [Shampoo](https://arxiv.org/abs/1802.09568) · [Muon 扩展实验](https://arxiv.org/abs/2502.16982) · [固定时间与固定数据的对照](https://arxiv.org/abs/2610.21555) · [高维鞍点](https://arxiv.org/abs/1406.2572) · [损失地形可视化](https://arxiv.org/abs/1712.09913) · [模式连通性](https://arxiv.org/abs/1802.10026) · [尺度对尖锐程度的影响](https://arxiv.org/abs/1703.04933) · [SAM](https://arxiv.org/abs/2010.01412) · [WSD](https://arxiv.org/abs/2410.05192) · [梯度噪声尺度](https://arxiv.org/abs/1812.06162) · [NTK](https://arxiv.org/abs/1806.07572) · [μP 超参迁移](https://arxiv.org/abs/2203.03466) · [PyTorch 分布式数据并行](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [LARS](https://arxiv.org/abs/1708.03888) · [LAMB](https://arxiv.org/abs/1904.00962) · [联邦平均](https://arxiv.org/abs/1602.05629) · [压缩与误差反馈](https://arxiv.org/abs/1901.09847)
### 凸优化，怎样证明六成已经是最好的设置
- 凸集与凸函数的定义
- 凸函数的一阶、二阶判别
- 局部最优即全局最优
- 强凸性与 Lipschitz 光滑性
- 约束优化与拉格朗日对偶
- 对偶间隙与强对偶性
- 线性规划与二次规划（了解）
- 次梯度与非光滑优化
- 近端梯度法（Proximal GD）与 L1 正则
### 梯度下降家族，每一步的方向和长度从哪里来
- 梯度下降（GD）的更新公式
- 学习率对收敛的影响：太大发散，太小太慢
- 凸光滑函数上 GD 的收敛率 ~15
- 条件数与收敛速度
- 随机梯度下降（SGD）与小批量
- SGD 噪声与逃离鞍点的条件、平坦极小的局限
- 批量大小与学习率的线性缩放规则 ~15
- 动量（Momentum）与 Nesterov 加速 ~15
- AdaGrad
- RMSProp
- Adam：一阶矩、二阶矩与偏差修正 ~20
- AdamW：解耦权重衰减 ~15
- Lion、Adafactor、Sophia 等优化器
- 二阶方法：牛顿法与拟牛顿（BFGS / L-BFGS）
- Shampoo 预条件与 Muon 近似正交化（了解） ~20
- 梯度裁剪与全局范数
### 非凸优化，四种方法会停在同一个地方吗
- 非凸损失的鞍点、平坦与尖锐极小
- 高维空间下鞍点与局部极小的判别条件
- 损失地形可视化与线性模式连通性 ~15
- 平坦极小与泛化（SAM 等）
- 学习率 warmup 的动机 ~15
- 学习率调度：step、cosine、linear、WSD ~15
- 梯度噪声尺度与临界 batch size ~20
- 神经正切核（NTK）与无限宽极限（了解）
- 特征学习 vs 懒惰训练（lazy regime）
- μP（Maximal Update Parametrization）与超参迁移 ~25
### 分布式优化，两家分店的平均数怎样合并
- 同步 / 异步 SGD
- 大批量训练：LARS / LAMB
- 梯度累积的等价性与细节
- 局部 SGD 与联邦平均（了解）
- 梯度压缩与稀疏化通信

## 1.7 数值计算与浮点 {pace=11}
> goal: 区分舍入、范围和问题本身的敏感性，定位第一次异常出现的位置，判断哪些环节应该提高精度。
> lab: 用 FP16 与 FP32 实跑一千次小更新，复现指数溢出并修正 softmax、log-sum-exp 和交叉熵。用矩阵、随机近似和 FFT 检验计算结果。
> verified: 2026-12-20
> src: [浮点数与舍入](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) · [IEEE 754 与 CUDA](https://docs.nvidia.com/cuda/floating-point/index.html) · [FP8 格式](https://arxiv.org/abs/2209.05433) · [微缩放格式](https://arxiv.org/abs/2310.10537) · [MXFP8 分块](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/mxfp8/mxfp8.html) · [NVFP4 训练比较](https://arxiv.org/abs/2610.24343) · [机器数间距](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html) · [稳定 softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.softmax.html) · [混合精度示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) · [数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [矩阵条件数](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html) · [BLAS](https://www.netlib.org/blas/) · [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) · [稀疏矩阵格式](https://docs.scipy.org/doc/scipy/reference/sparse.html) · [随机化矩阵分解](https://arxiv.org/abs/0909.4061) · [Nyström 近似](https://arxiv.org/abs/1303.1849) · [傅里叶变换](https://numpy.org/doc/stable/reference/routines.fft.html) · [cuDNN 块缩放](https://docs.nvidia.com/cudnn/operations/BlockScaling/)
### 浮点数，更新一千次为什么还是 1
- IEEE 754：符号位、指数位、尾数位
- FP32、FP16、BF16 的取值范围与精度对比 ~15
- FP8（E4M3 / E5M2）与 FP4 / MXFP 微缩放格式 ~20
- INT8 / INT4 整数表示
- 舍入误差与机器 epsilon
- 次正规数（denormal）与下溢
- 浮点加法不满足结合律：非确定性的来源
- Kahan 求和与高精度累加
### 数值稳定，追到第一个坏掉的中间量
- 上溢与下溢
- Softmax 的减最大值技巧 ~15
- log-sum-exp 技巧
- log 空间计算与对数概率
- 数值稳定的 sigmoid / BCE with logits
- 防止除零：epsilon 的位置与取值
- LayerNorm / RMSNorm 的数值细节
- 梯度爆炸与消失的数值视角
- Loss scaling 与动态损失缩放 ~15
- NaN / Inf 的排查流程
### 线性代数计算，两张账单为何让权重变号
- 病态问题与条件数
- 矩阵乘法的分块与缓存友好性
- BLAS / cuBLAS / GEMM
- 稀疏矩阵格式（CSR / COO）
- 随机化 SVD 与 Nyström 近似
- 结构化矩阵：Toeplitz、循环、Kronecker
- 快速傅里叶变换（FFT）与卷积

## 1.8 进阶计算，模型压缩到底该保留哪个方向 {pace=19}
> goal: 推导病态最小二乘的误差放大，用输入分布决定保留哪个方向，再只用矩阵向量积求一次带约束的修正。
> lab: 在同一层上比较按权重和按输出压缩的误差。交换校准集与测试集，记录结论反转的边界。用共轭梯度复核未压缩的岭回归解。
> verified: 2026-12-20
> src: [正规方程与条件数](https://fncbook.com/normaleqns/) · [NumPy 最小二乘](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) · [SVD-LLM](https://arxiv.org/abs/2403.07378) · [共轭梯度的适用条件](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html) · [PyTorch 的 Hessian 向量积](https://docs.pytorch.org/docs/stable/generated/torch.autograd.functional.hvp.html)
### 残差很小，为什么权重还能相差很远
- 从最小二乘的方向导数得到正规方程
- 通过奇异值推导条件数平方和弱方向的误差
- 用增广最小二乘实现岭回归并检查留出方向
### 从权重的截断误差到输出的截断误差
- 一层的输入二阶矩和真实输出误差
- 用 Cholesky 分解把加权低秩问题化成普通截断
- 分布改变、秩亏与正则化改变的目标
### 只问曲率，不造整张表
- Hessian 向量积的维度和计算次序
- 共轭方向、残差正交与两步求解
- 阻尼、预条件和失去正定性的反例
