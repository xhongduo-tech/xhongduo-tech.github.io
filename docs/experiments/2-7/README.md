# 2.7 两个核函数的三层验证

本次实跑前两层。环境为 Linux AArch64 隔离虚拟机、Python 3.12.3、PyTorch 2.16.0+cpu、Triton 3.9.0、NumPy 2.5.5。虚拟机使用 CPU，未连接 GPU。用同一份源码完成解释执行与离线编译。下面的命令在仓库根目录执行，建议在干净的 Linux 虚拟环境中安装这些版本。CPU 版 PyTorch 可从项目的 CPU wheel 索引安装。

## 第一步，逻辑与掩码

```sh
python3.12 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python3.12 -m pip install numpy==2.5.5 triton==3.9.0
TRITON_INTERPRET=1 python3.12 tools/triton_book_2_7.py --out checked.json
```

结果路径必须尚不存在。[脚本](../../../tools/triton_book_2_7.py)把两个算子分别与 PyTorch 参考结果比较，按元素检查绝对容差 1e-6、相对容差 1e-5，另查归一化后的行和及末端保护区。固定种子 27，输入为有限的连续 FP32 矩阵，包含 1000、全行 −1000、全零及随机值。加法按扁平轴分块，softmax 按行计算。长度 1、5、64、257、1000 覆盖单元素、整块和有尾部的输入。[十项记录](interpreter.json)中加法最大绝对差为零，softmax 最大约 1.49e-8。保护区只能发现越界写入的一部分，不能证明所有访存都正确。解释器按程序实例执行，不能据此评估并发、寄存器、吞吐或驱动兼容性。

## 第二步，离线编译

```sh
TRITON_INTERPRET=0 python3.12 tools/compile_book_2_7.py
```

[编译检查](../../../tools/compile_book_2_7.py)固定 Triton 3.9 的接口，使用其配套的 NVIDIA 后端、libdevice 和 ptxas。目标为 CUDA sm_80，四个 warp，FP32 指针，长度为运行时 i32。向量加法的块长 256 和 softmax 的块长 1、8、64、512、1024 均成功得到目标 PTX 及非空 cubin。编译器提示浮点融合的默认值可能在后续版本变化，复现请固定版本。编译成功不表示已在硬件上执行。

## 第三步，在 CUDA 机器测量

**本次没有实测这一步，也没有生成 GPU 带宽数据。** 在装有匹配驱动、带 CUDA 的 PyTorch 和兼容 Triton 的另一环境中运行。下面以额定显存带宽 2,039 GB/s 的 A100 80GB SXM 为例，换型号需以具体设备的十进制 GB/s 替换分母。若不传额定数值则只输出有效带宽。

```sh
TRITON_INTERPRET=0 python tools/triton_book_2_7.py --benchmark --peak-gbps 2039 --out gpu.json
```

程序先在当前设备检查小算例，再对 8192×1000、32768×1024 两种形状分别验证和计时。复用输出缓冲，预热十次，交替次序测十一轮，每轮用 CUDA 事件量二十次的平均时间，最后取中位数。两种算子的逻辑流量按每个元素分别 12 和 8 字节计算，未计建表、传输和权重加载。重复访问相同缓冲会利用缓存。有效带宽除以额定值只用于粗略比较，不能直接当作 DRAM 硬件计数器读数。请另记驱动、设备分区、功耗模式和同机负载。
