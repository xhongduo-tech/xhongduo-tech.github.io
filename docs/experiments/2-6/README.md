# 2.6 两层手写数字分类器

2026 年 12 月 19 日在 Apple 芯片 CPU、Python 3.12.16 和 PyTorch 2.16.0 上实跑。[训练脚本](../../../tools/train_book_2_6.py)只用张量与自动求导实现两层仿射变换、ReLU、稳定的分类损失和带动量的参数更新。没有使用 nn.Linear、优化器或预训练权重。

## 复现

用一个新目录存放四个原始压缩包。下列命令从 [Torchvision 的 MNIST 数据集实现](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)所列镜像读取。模型和图片都不随书分发。脚本先验证每个压缩包的 SHA-256、IDX 文件头和尺寸，运行时只需要本地数据。

```sh
python3.12 -m venv .venv-digits
.venv-digits/bin/python -m pip install torch==2.16.0
data=$(mktemp -d)
for name in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fsSL --retry 2 "https://ossci-datasets.s3.amazonaws.com/mnist/$name" -o "$data/$name"
done
.venv-digits/bin/python tools/train_book_2_6.py "$data" replay-digits.json
```

输出文件要用新名字。在仓库根目录执行，不对已有安装做变更。已对照 Torchvision 源码清单核验四份压缩包的 MD5，训练脚本另行固定了 SHA-256。本机另起进程完整重跑，[结果记录](metrics.json)逐字节相同。其他平台或库版本的最后几位可能不同。

## 怎么读记录

固定种子 26，两条 CPU 线程。把官方 60,000 个训练样本随机分为 55,000 份用于更新和 5,000 份用于选择轮次。像素先除以 255，再用训练部分的一个全局平均数与总体标准差标准化。网络宽度是 784、256、10，参数共 203,530 个。批量 128，保留最后一批。12 轮中的前 8 轮学习率 0.025，后 4 轮 0.005，动量 0.9。

训练损失是各步更新前的批平均损失按样本数加权。验证损失与正确数用该轮结束的参数一次性评估。选择验证正确数最高的轮次，遇到并列保留较早一次。只在选定参数后评估独立测试集。

本次选中第 12 轮，验证集答对 4,923/5,000，测试集答对 9,822/10,000。混淆矩阵按真实类别分行、预测类别分列。例如 4 被错判成 9 和 9 被错判成 4 都有 10 张。一次指定种子的重跑说明本机可以复现同一轨迹，不表示换训练集或种子也有同样的结果。

## 用四张小票追踪补位

在同一 Python 和 PyTorch 环境下运行 `python tools/profile_book_2_6.py profile-output`，目标目录须尚不存在。执行前先核对有效位置是否与逐条前向一致，并用 eager 后端检查整图捕获。计时为普通前向，没有启用编译加速。单线程，四个测试各预热 20 次，十二组计时轮换四种顺序，每个值为 400 次执行的平均微秒数。每次执行包含两个微批。已给定分组，不计排序。见[本次记录](times.json)。时间会随环境而变。

另起一次 CPU profiler 记录形状和内存，导出本地 trace.json，不参与计时。展开 pack 和 forward 对应的范围，四次矩阵乘法的左输入分别有 16、14、4、16 行，列数均为 128。请在本地查看追踪文件，注意其中可能包含机器相关信息。

## 检查右侧补齐和 JAX 变换

在同一环境安装 `transformers==5.23.0`、`safetensors==0.8.0` 与 `jax==0.12.1`。用 13.6 的[模型准备步骤](../13-6/README.md)获取同一版 SmolLM2-135M-Instruct。在仓库根目录执行以下命令，用模型目录替换第一条命令的末项。

```sh
python tools/encode_book_2_6.py /path/to/SmolLM2-135M-Instruct
python tools/jax_book_2_6.py
```

两者都是 CPU 实跑。前者直接读取骨干网络的最后一层，输出形状 (2, 5, 576)，有效末位下标为 0 和 4。与单条前向相比，误取末列的最大分量绝对差分别为 16.69949722290039 和 0。后者得到三条斜率 -4、0、4。未做 JAX 多设备或 CUDA 实测。
