---
part: 3
title: 机器学习与深度学习基础
subtitle: 从线性回归到 CNN / RNN / 生成模型 / 强化学习 —— 大模型之前必须掌握的全部范式
---
## 3.1 机器学习概论 {pace=10}
> goal: 给一张试读单确定预测时点、可用特征与标签，选择判错规则，说明为什么还需独立验收。
> lab: 从十三张试读单中挑出时间门槛，做留一交叉验证，用 scikit-learn 对照单层树并逐张解释错单。
> verified: 2026-12-19
> src: [训练与数据泄漏](https://scikit-learn.org/stable/common_pitfalls.html) · [交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html) · [目标编码的交叉拟合](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) · [词袋与 TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html) · [Focal Loss](https://arxiv.org/abs/1708.02002)
### 从六张试读单里选一条规则
- 监督、无监督、半监督、自监督、强化学习的区别
- 数据集、特征、标签、样本
- 假设空间、模型、参数与超参数
- 损失函数与风险：经验风险 vs 期望风险
- 训练集、验证集、测试集的职责
- 数据泄漏的常见形态
- 没有免费午餐定理
- 归纳偏置（inductive bias）的含义
- 参数模型与非参数模型
- 判别式模型与生成式模型
### 泛化与模型选择，换一位读者再试
- 偏差–方差权衡
- 过拟合、欠拟合与学习曲线 ~12
- 正则化：L1 / L2 / 提前停止 / 数据增强
- 交叉验证：k 折、留一、分层、时间序列划分
- 超参搜索：网格、随机、贝叶斯优化
- 基线模型的重要性
- 奥卡姆剃刀与模型复杂度
- 分布偏移：协变量偏移、标签偏移、概念漂移
### 特征工程与四张测试单
- 数值特征：标准化、归一化、分箱
- 类别特征：one-hot、目标编码、embedding
- 缺失值处理
- 文本特征：词袋与 TF-IDF
- 特征选择：过滤、包裹、嵌入
- 降维：PCA、t-SNE、UMAP
- 类别不平衡：重采样、代价敏感、focal loss
- 数据增强的通用思想

## 3.2 经典机器学习模型 {pace=11}
> goal: 解释读者偏好和书的形式为何要一起看，能根据任务、数据和标签选择模型并说明它的局限。
> lab: 在 800 张模拟试读单上比较手写规则、逻辑回归、随机森林、XGBoost 和小 MLP。写一页报告，解释多加一列后哪项成绩改变了。
> verified: 2026-12-19
> src: [线性模型](https://scikit-learn.org/stable/modules/linear_model.html) · [判别分析](https://scikit-learn.org/stable/modules/lda_qda.html) · [SVM](https://scikit-learn.org/stable/modules/svm.html) · [核近似](https://scikit-learn.org/stable/modules/kernel_approximation.html) · [高斯过程](https://scikit-learn.org/stable/modules/gaussian_process.html) · [集成方法](https://scikit-learn.org/stable/modules/ensemble.html) · [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) · [LightGBM](https://lightgbm.readthedocs.io/en/stable/Features.html) · [CatBoost](https://arxiv.org/abs/1706.09516) · [TabArena](https://arxiv.org/abs/2506.16791) · [TabPFN-3.5](https://arxiv.org/abs/2609.17895) · [高斯混合](https://scikit-learn.org/stable/modules/mixture.html) · [隐马尔可夫模型](https://web.stanford.edu/~jurafsky/slp3/A.pdf) · [条件随机场](https://arxiv.org/abs/1011.4088) · [主题模型](https://jmlr.org/papers/v3/blei03a.html) · [孤立森林](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
### 线性模型能分开哪几位读者
- 线性回归：最小二乘与法方程
- 逻辑回归：sigmoid、对数几率与交叉熵损失 ~12
- 多分类逻辑回归与 softmax 回归
- 岭回归、Lasso 与弹性网络
- 广义线性模型
- 感知机与线性可分
- 线性判别分析 LDA
### 核方法与支持向量机
- 最大间隔分类器
- 支持向量机的对偶形式
- 核技巧与常用核函数
- 软间隔与 hinge loss
- 核岭回归与高斯过程
- 随机傅里叶特征
### 树模型、集成与四种模型的对照实验
- 决策树：信息增益、基尼指数
- 剪枝与过拟合
- 随机森林与 Bagging
- AdaBoost
- 梯度提升（GBDT）原理 ~15
- XGBoost / LightGBM / CatBoost 的工程差异
- 为什么表格数据上树模型仍很强
- Stacking 与模型融合
### 从留言、浏览顺序和借阅记录中学习
- k 近邻与距离度量
- 朴素贝叶斯与 NB 文本分类
- 聚类：k-means、层次聚类、DBSCAN
- 高斯混合与 EM
- 隐马尔可夫模型与 Viterbi / 前向后向算法 ~15
- 条件随机场 CRF
- 主题模型：LDA（Latent Dirichlet Allocation）
- 推荐系统基础：协同过滤与矩阵分解
- 异常检测：Isolation Forest 等

## 3.3 评估指标与实验方法 {pace=9}
> goal: 选出一份能交给辅导员的名单，说明排序、概率和实际接待人数如何改变判断。
> lab: 从十张试读单逐点画出 PR 与 ROC，解释准确率的盲点。再重复五次配对实验，报告差值和波动。
> verified: 2026-12-19
> src: [scikit-learn 分类与回归指标](https://scikit-learn.org/stable/modules/model_evaluation.html) · [平均精确率](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [NDCG](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) · [概率校准](https://scikit-learn.org/stable/modules/calibration.html) · [置信度与 ECE](https://arxiv.org/abs/1706.04599) · [基准方差](https://arxiv.org/abs/2103.03098) · [等效检验与重复次数](https://arxiv.org/abs/2610.23700) · [PyTorch 复现说明](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
### 同样错三十四张，分类、回归和排序怎么评
- 混淆矩阵：TP / FP / FN / TN
- 准确率、精确率、召回率与 F1
- Macro / Micro / Weighted 平均
- ROC 曲线与 AUC
- PR 曲线与 Average Precision
- 校准：Brier 分数、ECE、可靠性图
- 回归指标：MSE、MAE、R²、MAPE
- Top-k 准确率与排序指标：MRR、NDCG
### 配对实验与错误分析
- 消融实验（ablation）的设计原则
- 随机种子与方差：报告均值 ± 标准差
- 对照实验与单变量原则
- 学习曲线与数据规模实验
- 错误分析：按切片评估
- 离线指标与线上指标的差异
- 可复现性清单

## 3.4 神经网络基础 {pace=11}
> goal: 先用九个参数解决四次选书，再查明相同的网络为何会在不同起点走向不同结果。
> lab: 仅用 NumPy 手写三层 ReLU 网络的前向与反向，检查梯度，对照两种初始化各训练 500 步。
> verified: 2026-12-19
> src: [万能逼近](https://doi.org/10.1016/S0893-6080%2805%2980131-5) · [SELU](https://arxiv.org/abs/1706.02515) · [GELU](https://arxiv.org/abs/1606.08415) · [GELU 实现](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GELU.html) · [Swish](https://arxiv.org/abs/1710.05941) · [Mish](https://arxiv.org/abs/1908.08681) · [GLU 变体](https://arxiv.org/abs/2002.05202) · [交叉熵](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html) · [三元组](https://arxiv.org/abs/1503.03832) · [Focal Loss](https://arxiv.org/abs/1708.02002) · [CTC](https://distill.pub/2017/ctc/) · [Glorot 初始化](https://proceedings.mlr.press/v9/glorot10a.html) · [He 初始化](https://arxiv.org/abs/1502.01852) · [PyTorch 初始化](https://docs.pytorch.org/docs/2.16/nn.init.html) · [残差与 Fixup](https://arxiv.org/abs/1901.09321) · [共享嵌入](https://arxiv.org/abs/1608.05859) · [正交初始化](https://arxiv.org/abs/1312.6120) · [μP](https://arxiv.org/abs/2203.03466) · [宽度和深度共同缩放](https://arxiv.org/abs/2603.00541)
### 用九个参数搭一个选书网络
- 生物神经元与人工神经元的类比与差异
- 加权求和 + 非线性激活
- 多层感知机（MLP）结构
- 万能逼近定理 ~12
- 深度的意义：表达能力与层级特征
- 参数量与 FLOPs 的计算
- 宽度 vs 深度的取舍
### 激活函数怎样传递分数
- Sigmoid 与饱和问题
- Tanh
- ReLU 及死亡 ReLU
- Leaky ReLU、PReLU、ELU、SELU
- GELU 的定义与近似
- Swish / SiLU
- Softplus 与 Mish
- GLU 家族：GeGLU、SwiGLU、ReGLU（预览）
- Softmax 及其温度
- 激活函数的梯度特性对比
### 从损失函数读出更新方向
- 均方误差与平均绝对误差
- Huber 损失
- 二元交叉熵
- 多类别交叉熵与标签平滑 ~12
- Hinge 与 margin loss
- 对比损失与三元组损失
- KL 散度损失
- Focal loss
- CTC 损失（了解）
- 损失函数与概率模型的对应关系
### 初始化与三层网络的完整训练
- 为什么不能全零初始化
- Xavier / Glorot 初始化的推导 ~15
- He / Kaiming 初始化的推导 ~15
- 残差分支的缩放初始化
- 嵌入与输出层初始化
- 正交初始化与 μP 初始化的联系

## 3.5 反向传播 {pace=12}
> goal: 从两次乘法推到一整层网络，能解释权重与输入的梯度、分支累加和批量平均，并检查反向实现。
> lab: 写一个 micrograd 风格的自动微分引擎，用月牙数据训练小网络。再手算并核对广播、卷积和层归一化的梯度。
> verified: 2026-12-19
> src: [PyTorch 自动微分机制](https://docs.pytorch.org/docs/2.16/notes/autograd.html) · [混合精度与梯度裁剪](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html) · [micrograd](https://github.com/karpathy/micrograd) · [月牙数据](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html) · [Unfold](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Unfold.html) · [Fold](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Fold.html) · [LayerNorm](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LayerNorm.html)
### 从两次乘法推到多层网络
- 计算图的表示：节点、边、局部梯度
- 链式法则在计算图上的应用
- 前向缓存与反向复用
- 单神经元反向推导
- MLP 逐层反向传播的矩阵形式 ~20
- 梯度的累加：分支汇合处的求和
- 批量数据下的梯度平均
- 计算量：反向约为前向的 2 倍 ~12
- 内存：为什么训练比推理占用更多显存
### 梯度消失、爆炸与检验
- 梯度消失：成因与表现
- 梯度爆炸：成因与表现
- 残差连接对梯度流的帮助
- 归一化层与梯度稳定
- 梯度裁剪
- 梯度检验的实现
- 观察梯度范数与更新 / 权重比例
- 死神经元与诊断
### 写自动微分引擎，训练月牙分类器
- 实现标量 Value 类与 autograd ~25
- 实现 Tensor 级自动微分与广播反向
- 手写 Linear / ReLU / Softmax-CE 的 forward / backward
- 手写 Conv2d 的 forward / backward（im2col）
- 手写 LayerNorm 的 backward
- 对比 PyTorch autograd 验证正确性

## 3.6 优化器与训练技巧 {pace=11}
> goal: 在同样的训练预算下比较 SGD 与 AdamW，定位训练失败的步骤，再为只能部署一个小模型的分店选方案。
> lab: 在 CIFAR-10 的 1,500 张图上比较优化器、学习率、预热和权重衰减共 24 种配置，画热力图并换种子做配对复查。
> verified: 2026-12-20
> src: [CIFAR-10 原始数据](https://www.cs.toronto.edu/~kriz/cifar.html) · [学习率范围测试](https://arxiv.org/abs/1506.01186) · [余弦退火](https://arxiv.org/abs/1608.03983) · [解耦权重衰减](https://arxiv.org/abs/1711.05101) · [AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) · [批量与学习率](https://arxiv.org/abs/1706.02677) · [混合精度](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html) · [Karpathy 训练笔记](https://karpathy.github.io/2019/04/25/recipe/) · [权重平均工具](https://docs.pytorch.org/docs/2.16/optim.html) · [SWA](https://arxiv.org/abs/1803.05407) · [模型汤](https://arxiv.org/abs/2203.05482) · [知识蒸馏](https://arxiv.org/abs/1503.02531) · [量化感知训练](https://arxiv.org/abs/1712.05877) · [PyTorch 2.16 分布式数据并行](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html) · [变长序列的梯度累积](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)
### CIFAR-10 上的二十四次训练
- Mini-batch 训练流程
- 学习率的选取：LR range test ~12
- warmup + cosine decay 标准配方
- 权重衰减的作用与取值
- batch size 与泛化
- 梯度累积，按有效目标合并两进程的反馈
- 提前停止与检查点选择
- 训练 / 验证曲线诊断：过拟合、欠拟合、学习率过大
- 先过拟合一个小 batch（sanity check）
- 数据打乱与采样策略
- 课程学习（Curriculum Learning）
### 从第一次异常排查训练故障
- 损失不下降的排查清单 ~12
- 损失出现 NaN 的排查清单
- 梯度范数、激活分布与权重更新比的监控
- 数据管线 bug：标签错位、增强错误
- 学习率与 batch size 的联合调参
- Karpathy 的「训练神经网络的配方」要点
### 从两位老师到一个小模型
- 集成与蒸馏的关系
- 指数滑动平均（EMA）权重 ~12
- 随机权重平均 SWA
- 模型汤（Model Soups）与权重插值
- 知识蒸馏：软标签与温度 ~12
- 剪枝与稀疏化（预览）
- 量化感知训练（预览）

## 3.7 正则化与归一化 {pace=11}
> goal: 查清分类器为什么认错了线索，同一张图为什么受其他图影响，再选择适合的训练方法与归一化轴。
> lab: 手写 BatchNorm、LayerNorm 与 RMSNorm，比较激活的行列统计量与达到同一损失所需的更新步数。
> verified: 2026-12-19
> src: [PyTorch 批归一化](https://docs.pytorch.org/docs/2.16/generated/torch.nn.BatchNorm1d.html) · [AdamW](https://arxiv.org/abs/1711.05101) · [随机深度](https://arxiv.org/abs/1603.09382) · [Mixup](https://arxiv.org/abs/1710.09412) · [CutMix](https://arxiv.org/abs/1905.04899) · [RandAugment](https://arxiv.org/abs/1909.13719) · [对抗训练](https://arxiv.org/abs/1706.06083) · [批归一化](https://arxiv.org/abs/1502.03167) · [优化机制再检验](https://arxiv.org/abs/1805.11604) · [层归一化](https://arxiv.org/abs/1607.06450) · [实例归一化](https://arxiv.org/abs/1607.08022) · [组归一化](https://arxiv.org/abs/1803.08494) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [权重归一化](https://arxiv.org/abs/1602.07868) · [谱归一化](https://arxiv.org/abs/1802.05957) · [QKNorm](https://arxiv.org/abs/2010.04245) · [Pre-LN与Post-LN](https://arxiv.org/abs/2002.04745) · [DeepNorm](https://arxiv.org/abs/2203.00555) · [NFNet](https://arxiv.org/abs/2102.06171) · [Dynamic Tanh](https://arxiv.org/abs/2503.10622) · [TaperNorm](https://arxiv.org/abs/2602.10408)
### 图卡上的角标与正则化
- L2 正则与权重衰减的区别（在 Adam 下） ~12
- L1 正则与稀疏
- Dropout 的原理与集成视角
- DropConnect、DropPath、Stochastic Depth
- 数据增强：翻转、裁剪、Mixup、CutMix、RandAugment
- 标签平滑
- 噪声注入
- 早停作为正则
- 对抗训练
### 同一张图为什么换一批就变分
- 内部协变量偏移假说及其争议
- Batch Normalization 公式与训练 / 推理差异 ~15
- BN 的优势与局限（小 batch、序列）
- Layer Normalization ~15
- Instance / Group Normalization
- RMSNorm 为什么省掉减均值 ~12
- 权重归一化与谱归一化
- QK-Norm 与 Transformer 稳定性
- Pre-LN vs Post-LN 的梯度分析 ~15
- DeepNorm 与超深层网络
- 无归一化网络（NFNet、Dynamic Tanh）

## 3.8 卷积神经网络 {pace=10}
> goal: 从九格图推到 ResNet-18，沿着尺寸与梯度读懂卷积网络，区分模型响应与能够验证的分类线索。
> lab: 冻结已在 CIFAR-10 上训练过的 ResNet-18，用 1200 张图重训分类头，在一万张测试图上检验能否超过 93%，画出卷积核、特征图与 Grad-CAM。
> verified: 2026-12-19
> src: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [公开权重与预处理](https://huggingface.co/edadaltocg/resnet18_cifar10) · [PyTorch 卷积](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Conv2d.html) · [LeNet](https://doi.org/10.1109/5.726791) · [AlexNet](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) · [卷积尺寸](https://arxiv.org/abs/1603.07285) · [VGG](https://arxiv.org/abs/1409.1556) · [Inception](https://arxiv.org/abs/1409.4842) · [ResNet](https://arxiv.org/abs/1512.03385) · [DenseNet](https://arxiv.org/abs/1608.06993) · [MobileNet](https://arxiv.org/abs/1704.04861) · [EfficientNet](https://arxiv.org/abs/1905.11946) · [ConvNeXt](https://arxiv.org/abs/2201.03545) · [ConvNeXt V2](https://arxiv.org/abs/2301.00808) · [InceptionNeXt](https://arxiv.org/abs/2303.16900) · [U-Net](https://arxiv.org/abs/1505.04597) · [R-CNN](https://arxiv.org/abs/1311.2524) · [Faster-R-CNN](https://arxiv.org/abs/1506.01497) · [YOLO](https://arxiv.org/abs/1506.02640) · [DETR](https://arxiv.org/abs/2005.12872) · [Grad-CAM](https://arxiv.org/abs/1610.02391) · [显著图](https://arxiv.org/abs/1312.6034) · [纹理与形状偏好](https://arxiv.org/abs/1811.12231)
### 一扇滑窗怎样读完一张图
- 卷积的数学定义与互相关
- 局部连接、参数共享与平移等变性
- 步长、填充、膨胀（dilation）
- 输出尺寸公式
- 感受野的计算
- 池化：最大、平均、全局平均池化
- 1×1 卷积
- 深度可分离卷积
- 转置卷积与上采样
- 卷积的 im2col 与 GEMM 实现
### 从手写数字到重训 ResNet-18 分类头
- LeNet、AlexNet
- VGG：小卷积核堆叠
- Inception 与多尺度并行
- ResNet：残差连接 ~15
- DenseNet
- MobileNet 与 EfficientNet
- ConvNeXt：现代化的卷积网络
- U-Net 与分割
- 目标检测概览：R-CNN 系列、YOLO、DETR
- 迁移学习与微调
### 模型从哪里认出了猫
- 卷积核与特征图可视化
- Grad-CAM 与显著图
- 对抗样本与鲁棒性
- 神经网络的纹理偏好 vs 形状偏好

## 3.9 循环神经网络 {pace=11}
> goal: 区分谁追谁，追踪早先的字怎样影响末尾的选择，判断哪些逐字任务能看到后文、哪些计算可以并行。
> lab: 手算并核查穿过三步的梯度，用 Tiny Shakespeare 训练字符级 RNN 和 LSTM，比较两次初始化下的验证困惑度和生成台词。
> verified: 2026-12-19
> src: [Tiny Shakespeare](https://github.com/karpathy/char-rnn) · [LSTM](https://pubmed.ncbi.nlm.nih.gov/9377276/) · [遗忘门](https://pubmed.ncbi.nlm.nih.gov/11032042/) · [PyTorch RNN](https://docs.pytorch.org/docs/2.16/generated/torch.nn.RNN.html) · [LSTM 参数](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html) · [GRU 实现](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html) · [变长序列打包](https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pack_padded_sequence.html) · [梯度裁剪](https://arxiv.org/abs/1211.5063) · [GRU](https://arxiv.org/abs/1406.1078) · [Seq2Seq](https://arxiv.org/abs/1409.3215) · [曝光偏差与采样](https://arxiv.org/abs/1506.03099) · [注意力](https://arxiv.org/abs/1409.0473) · [TCN](https://arxiv.org/abs/1803.01271) · [RWKV](https://arxiv.org/abs/2305.13048) · [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Mamba-3](https://arxiv.org/abs/2603.15569)
### 读到最后一个字，还记得谁在追吗
- 序列建模的基本问题：变长、顺序、依赖
- 朴素 RNN 与按时间展开
- BPTT 与截断 BPTT ~12
- 梯度消失在时间维度上的体现
- LSTM：输入门、遗忘门、输出门与细胞状态 ~15
- GRU
- 双向 RNN
- 深层 RNN 与残差
- 梯度裁剪在 RNN 中的必要性
- 序列填充、打包与掩码
### 用莎士比亚的剧本训练逐字预测器
- 语言模型：预测下一个字符 / 词
- 序列标注：词性、NER
- Seq2Seq 编码器–解码器结构
- Teacher Forcing 与曝光偏差 ~12
- Beam Search
- 序列到序列的瓶颈：定长向量压缩
- 时序卷积网络 TCN
- 为什么 RNN 难以并行
- 现代回归：RWKV、Mamba 等线性循环模型（预览）

## 3.10 生成模型基础 {pace=12}
> goal: 从手写书签出发，比较逐格预测、潜变量、对抗训练、可逆变换和逐步去噪怎样生成新图，识别验收时会漏掉的问题。
> lab: 在 MNIST 手写数字上训练 VAE 和 DDPM，对照两次初始化、16 与 64 轮训练的验证损失、样本可辨性与预测类别分布。
> verified: 2026-12-19
> src: [MNIST 发行文件与校验值](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) · [去噪自编码器](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf) · [PixelRNN](https://arxiv.org/abs/1601.06759) · [能量模型](https://arxiv.org/abs/1903.08689) · [IS](https://arxiv.org/abs/1606.03498) · [FID](https://arxiv.org/abs/1706.08500) · [FID评估局限](https://arxiv.org/abs/2401.09603) · [VAE](https://arxiv.org/abs/1312.6114) · [β-VAE](https://arxiv.org/abs/1804.03599) · [解耦的假设](https://arxiv.org/abs/1811.12359) · [后验坍缩](https://arxiv.org/abs/1901.05534) · [VQ-VAE](https://arxiv.org/abs/1711.00937) · [GAN](https://arxiv.org/abs/1406.2661) · [WGAN](https://arxiv.org/abs/1701.07875) · [梯度惩罚](https://arxiv.org/abs/1704.00028) · [谱归一化](https://arxiv.org/abs/1802.05957) · [StyleGAN](https://arxiv.org/abs/1812.04948) · [条件GAN](https://arxiv.org/abs/1411.1784) · [归一化流](https://arxiv.org/abs/1505.05770) · [RealNVP](https://arxiv.org/abs/1605.08803) · [Glow](https://arxiv.org/abs/1807.03039) · [MAF](https://arxiv.org/abs/1705.07057) · [IAF](https://arxiv.org/abs/1606.04934) · [DDPM](https://arxiv.org/abs/2006.11239) · [余弦日程](https://arxiv.org/abs/2102.09672) · [速度参数化](https://arxiv.org/abs/2202.00512) · [得分匹配](https://arxiv.org/abs/1907.05600) · [SDE与ODE](https://arxiv.org/abs/2011.13456) · [DDIM](https://arxiv.org/abs/2010.02502) · [无分类器引导](https://arxiv.org/abs/2207.12598) · [潜在扩散](https://arxiv.org/abs/2112.10752) · [FiST](https://arxiv.org/abs/2609.32376)
### 只用两格纸试印手写数字
- 显式密度 vs 隐式密度模型
- 自回归模型：链式分解
- 潜变量模型
- 能量模型
- 评估生成模型：Likelihood、FID、IS、人类评估
### 从还原一张图到画出新图
- 自编码器与瓶颈
- 去噪自编码器
- VAE 的概率图模型 ~15
- ELBO 推导 ~25
- 重参数化技巧
- KL 项与重构项的权衡
- β-VAE 与解耦表示
- 后验坍缩（posterior collapse）
- VQ-VAE 与离散潜变量 ~15
### 请人挑错，还是让画法可逆
- GAN 的博弈目标
- 训练不稳定与模式坍缩
- WGAN、谱归一化与梯度惩罚
- StyleGAN 概览
- 条件 GAN
- 归一化流：可逆变换与变量替换
- RealNVP / Glow
- 自回归流
### 从噪声中画出一批手写数字
- 前向加噪过程
- 反向去噪过程
- DDPM 的训练目标 ~25
- 噪声预测、x0 预测与 v 预测
- 得分匹配（Score Matching）与 Langevin 采样 ~20
- SDE 视角与概率流 ODE
- DDIM 与加速采样
- Classifier-free guidance
- 潜在扩散（LDM）

## 3.11 表征学习与自监督 {pace=11}
> goal: 区分能认出同一张照片和能认出同一类主体，选择预训练任务，判断表征能否迁移到新图和新店。
> lab: 在 CIFAR-10 上实跑 SimCLR 风格的预训练，对照三次随机初始化和四个预训练检查点，用冻结特征做线性探测。
> verified: 2026-12-19
> src: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [特征迁移](https://arxiv.org/abs/1411.1792) · [拼图](https://arxiv.org/abs/1603.09246) · [旋转预测](https://arxiv.org/abs/1803.07728) · [InfoNCE](https://arxiv.org/abs/1807.03748) · [SimCLR](https://arxiv.org/abs/2002.05709) · [MoCo](https://arxiv.org/abs/1911.05722) · [BYOL](https://arxiv.org/abs/2006.07733) · [SimSiam](https://arxiv.org/abs/2011.10566) · [SwAV](https://arxiv.org/abs/2006.09882) · [DINO](https://arxiv.org/abs/2104.14294) · [DINOv3](https://arxiv.org/abs/2508.10104) · [BERT](https://arxiv.org/abs/1810.04805) · [MAE](https://arxiv.org/abs/2111.06377) · [GPT-3](https://arxiv.org/abs/2005.14165) · [I-JEPA](https://arxiv.org/abs/2301.08243) · [JEPADepth](https://arxiv.org/abs/2607.26600) · [CLIP](https://arxiv.org/abs/2103.00020) · [域适应](https://arxiv.org/abs/1505.07818) · [领域泛化](https://arxiv.org/abs/2007.01434) · [原型网络](https://arxiv.org/abs/1703.05175) · [MAML](https://arxiv.org/abs/1703.03400) · [持续学习](https://arxiv.org/abs/1612.00796) · [PCGrad](https://arxiv.org/abs/2001.06782)
### 图卡的哪一列值得留下
- 好的表示是什么：可迁移、可解耦、紧凑
- 嵌入空间与度量学习
- 线性探测与微调评估
- 预训练–微调范式的历史
- 表征坍缩问题
### 给裁剪过的照片找搭档
- 前置任务（pretext）：拼图、旋转预测
- 对比学习：InfoNCE 与负样本 ~15
- SimCLR、MoCo
- 无负样本方法：BYOL、SimSiam
- 聚类式方法：SwAV、DINO
- 掩码建模：BERT 式与 MAE ~15
- 自回归预训练：GPT 式
- JEPA：在表征空间预测 ~15
- 多模态对比：CLIP（预览）
### 分店只有四张标好类别的照片
- 特征提取与微调
- 域适应与领域泛化
- 少样本学习与元学习：MAML、原型网络
- 持续学习与灾难性遗忘（预览）
- 多任务学习与梯度冲突

## 3.12 强化学习基础 {pace=12}
> goal: 从六张试读单走到会移动的书架，计算动作的长期价值，再判断怎样为逐字生成的回答分配奖励。
> lab: 用 PyTorch 和 Gymnasium 训练 REINFORCE 与 PPO 平衡 CartPole，比较五个种子下的回报曲线、方差与实际交互步数。
> verified: 2026-12-19
> src: [Sutton 与 Barto 教材](http://incompleteideas.net/book/the-book-2nd.html) · [策略梯度定理](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [时限与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · [逆强化学习](https://people.eecs.berkeley.edu/~russell/papers/ml00-irl.pdf) · [奖励塑形](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) · [赛船案例](https://openai.com/index/faulty-reward-functions/) · [AlphaGo](https://www.nature.com/articles/nature16961) · [DQN](https://arxiv.org/abs/1312.5602) · [Double-DQN](https://arxiv.org/abs/1509.06461) · [Dueling](https://arxiv.org/abs/1511.06581) · [优先回放](https://arxiv.org/abs/1511.05952) · [致命三元组](https://arxiv.org/abs/1812.02648) · [GAE](https://arxiv.org/abs/1506.02438) · [TRPO](https://arxiv.org/abs/1502.05477) · [PPO](https://arxiv.org/abs/1707.06347) · [DDPG](https://arxiv.org/abs/1509.02971) · [TD3](https://arxiv.org/abs/1802.09477) · [SAC](https://arxiv.org/abs/1801.01290) · [Dreamer](https://arxiv.org/abs/1912.01603) · [离线强化学习](https://arxiv.org/abs/2005.01643) · [CQL](https://arxiv.org/abs/2006.04779) · [多智能体](https://arxiv.org/abs/1706.02275) · [AlphaZero](https://arxiv.org/abs/1712.01815) · [可验证奖励的缺口](https://arxiv.org/abs/2604.15149) · [Mu-GRPO](https://arxiv.org/abs/2605.17570)
### 六张试读单能替店员选行动吗
- 智能体、环境、状态、动作、奖励
- 马尔可夫决策过程（MDP）
- 回报、折扣因子与回合
- 策略：确定性与随机
- 状态价值 V 与动作价值 Q
- 贝尔曼方程（期望与最优） ~15
- 探索与利用：ε-greedy、UCB、Thompson 采样
- 同策略（on-policy）与异策略（off-policy）
### 一天只见三步，怎样估计长期价值
- 动态规划：策略评估、策略迭代、价值迭代
- 蒙特卡洛方法
- 时序差分（TD）与 TD(λ)
- SARSA 与 Q-learning
- 函数逼近与 DQN
- Double DQN、Dueling、优先经验回放
- 致命三元组：函数逼近 + bootstrapping + off-policy
### 从一次抽签走到平衡小车
- 策略梯度定理 ~20
- REINFORCE
- 基线与方差缩减
- Actor–Critic
- 优势函数与 GAE ~15
- TRPO：信赖域
- PPO：裁剪目标 ~20
- 熵正则与探索
- 连续动作：DDPG、TD3、SAC
### 让会行动的助手学到正确目标
- 模型基 RL 与世界模型
- 离线强化学习
- 逆强化学习与模仿学习
- 多智能体强化学习
- 稀疏奖励与奖励塑形
- 奖励黑客（reward hacking）的早期案例
- 蒙特卡洛树搜索（MCTS）与 AlphaGo / AlphaZero ~15
- 序列决策视角下的语言生成
