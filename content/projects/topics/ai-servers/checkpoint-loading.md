---
title: 权重加载路径与首字节延迟
summary: 读完权重不等于服务就绪。用一个能跑的分片流水线复算冷启动，手写两个小张量查清映射偏移，再把启动日志对上用户看到首字的时刻。
points:
  - 分片读取与拷卡的重叠
  - safetensors 偏移与 GGUF 对齐
  - 服务就绪、首字节与首个可见词元
src: "[vLLM v0.35.0 加载顺序](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/model_loader/base_loader.py) · [加载配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/load.py) · [safetensors 格式](https://github.com/huggingface/safetensors#format) · [GGUF 规范](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [llama.cpp 加载器](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model-loader.cpp) · [Python mmap](https://docs.python.org/3.12/library/mmap.html)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/edge-workstations, ai-servers/storage-io, llm-inference/vllm-arch, llm-inference/vllm-perf, ai-servers/pcie-cxl]
tags: [权重加载, safetensors, GGUF, mmap, 冷启动, TTFT]
---

## 盘快了五倍，为什么启动只快七秒

某个服务启动时要读 140 GB 权重。把读取带宽从 14 GB/s 提高到 80 GB/s，文件读取从 10 秒缩短到 1.75 秒。运维同学把两数一减，预计节省 8.25 秒。但用户要等的是第一段能读的文字。文件读取能和拷卡重叠多少？最后一片数据何时落到最后一块卡？请求落在启动过程的哪一刻？先看第一个问题。

{{fig:checkpoint-loading-stages|把六类工作分别计时。这里按资源分类，实际执行顺序由版本、模型和设备决定。}}

在 [vLLM v0.35.0 的 BaseModelLoader](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/model_loader/base_loader.py) 中，可以找到模型初始化、`load_weights` 和 `process_weights_after_loading` 三个不同的观测点。模型对象初始化结束时，文件中的权重可能还没装入。部分转换可以随张量加载进行，但加载返回后仍有单独的处理入口。需要重排、量化或合并的模型，应检查究竟在哪个阶段产生临时张量，以及何时释放。

下一步还要为 KV 缓存定容，完成必要的编译、图捕获和预热。不同执行路径可能在剖析阶段就触发编译。若一个大计时器包住了小计时器，直接相加会重复计算。下面先做一个各段互不嵌套的受控算例，再把限制逐项放开。

## 两个工位怎样接力

假设一台八卡主机只需从存储读一份权重。十个等大的分片各 14 GB，各片分给目标设备后，主机到设备的**合计有效带宽**取 50 GB/s。该数字已经包含所有卡，不能再乘八。每片先读完，才能拷入显存。读和拷各有一个工位，能用双缓冲处理相邻分片。暂不计下载、初始化和文件打开的固定时间。

把读一片和拷一片分别记为 $r,c$。第一片需要 $r+c$ 秒。之后两个工位中较慢的那个决定出片间隔，$n$ 片需要

$$T_{\text{搬运}}=r+c+(n-1)\max(r,c)$$

把后处理、编译与图捕获、显存剖析分别假设为额外的 2、20、3 秒，全部串在搬运之后。代码按事件推进，除等分片外也能处理大小不均的情况。这里假设读和拷能各自持续跑满，两个缓冲区都能容纳最大片。所有带宽与耗时都是教学参数。

```python
from math import isclose

def startup(sizes, read, copy=50, tail=25):
    if min(read, copy) <= 0 or not sizes or min(sizes) <= 0:
        raise ValueError("带宽和分片大小必须为正")
    disk = gpu = 0.0
    free = [0.0, 0.0]
    for i, size in enumerate(sizes):
        slot = i % 2
        disk = max(disk, free[slot]) + size / read
        gpu = max(disk, gpu) + size / copy
        free[slot] = gpu
    serial = sum(sizes) * (1/read + 1/copy)
    return serial + tail, gpu + tail

for speed in (14, 80, 100):
    serial, overlap = startup([14]*10, speed)
    r, c = 14/speed, 14/50
    assert isclose(overlap, r + c + 9*max(r,c) + 25)
    print(speed, f"串行 {serial:.3f} 秒，流水 {overlap:.3f} 秒")

for parts in ([140], [14]*10, [7]*10, [14]*9+[7,7]):
    _, total = startup(parts, 14)
    print(sum(parts), "GB", len(parts), "片", f"{total:.3f} 秒")
```
```output
14 串行 37.800 秒，流水 35.280 秒
80 串行 29.550 秒，流水 27.975 秒
100 串行 29.200 秒，流水 27.940 秒
140 GB 1 片 37.800 秒
140 GB 10 片 35.280 秒
70 GB 10 片 30.140 秒
140 GB 11 片 35.140 秒
```

单盘读取慢，拷卡只在末尾多出最后一片的 0.28 秒。换成阵列，先读第一片要 0.175 秒，之后拷卡用了整整 2.8 秒。与原方案相比省下 **7.305 秒**。再把读带宽从 80 提到 100 GB/s，只能让第一片早到 35 毫秒。若没有并行拷贝，反而会看到最初预期的 8.25 秒差值。

{{fig:checkpoint-loading-coldstart|总条长按时间绘制。每条中读和拷重叠的时间只计一次。启动后段合计 25 秒，未含下载、排队与首轮生成。}}

两处反例值得自己改参数。只把最后一片拆开，单盘的读取总量没变，却缩短了最后一次拷贝。若每多开一个文件会增加 200 毫秒不可重叠的协调开销，这次拆分就得不偿失。另一种方案是直接读取占用一半字节的预量化文件，仍分十片。这组假设下只省 5.14 秒。若仍要读 140 GB 原文件、到设备上才做量化，连这部分读取收益也没有。量化后还可能需要额外的缩放参数或布局转换。

## 在本机检查一个张量的偏移

`mmap` 让进程通过一段虚拟地址访问文件。建立映射不等于每一页都在内存中，更不等于数据已在 GPU 上。定位错字节时，即使整段都在页缓存里，结果也会错。

{{fig:checkpoint-loading-formats|左侧是 safetensors 的相对区间，右侧是 GGUF 的对齐数据区。文件开头、数据区开头、映射起点可能各不相同。}}

下面用标准库生成一份极小的 safetensors 文件，写入两个各含两个有符号 32 位整数的张量。头八字节按小端无符号整数给出 JSON 头长度。JSON 内的区间左闭右开，起点是**数据区开头**。特意取第二个张量，使得正确偏移与两种错法都不同。

```python
import json, mmap, struct, tempfile

header = json.dumps({
    "a": {"dtype": "I32", "shape": [2], "data_offsets": [0, 8]},
    "b": {"dtype": "I32", "shape": [2], "data_offsets": [8, 16]},
}, separators=(",", ":")).encode()
header += b" " * (-len(header) % 8)
raw = struct.pack("<Q", len(header)) + header + struct.pack("<4i", 1, 2, 3, 4)

with tempfile.TemporaryFile() as f:
    f.write(raw)
    f.flush()
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        base = 8 + struct.unpack_from("<Q", buf)[0]
        begin, end = json.loads(buf[8:base])["b"]["data_offsets"]
        assert 0 <= begin <= end <= len(buf) - base and end - begin == 8
        print("数据起点", base, "目标起点", base+begin)
        print("从文件头数", buf[begin:end])
        print("漏加相对偏移", struct.unpack_from("<2i", buf, base))
        got = struct.unpack_from("<2i", buf, base + begin)
        print("正确值", got)
        assert got == (3, 4)
```
```output
数据起点 120 目标起点 128
从文件头数 b'{"a":{"d'
漏加相对偏移 (1, 2)
正确值 (3, 4)
```

第一种错法把 JSON 的一段当成整数数据。第二种更危险，读出的整数看起来很合理，甚至形状也没错，只是拿到了另一个张量。真实加载验收要对照张量名和已知样本值。这个实验只解析刚刚构造的文件，不能代替格式库对外部文件的完整检查。

在 GGUF 中，张量信息表中的偏移也从数据区起算，但数据区开始前可能有按 `general.alignment` 补齐的空隙。一个 GGUF 文件可以容纳整个模型，[llama.cpp 加载器](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model-loader.cpp)也支持一组拆分文件。不要把“文件格式”“文件个数”“进程怎样切参数”混为一谈。用了十个文件并不意味着每个进程只读十分之一。

另一个容易混淆的对齐来自操作系统。上例把整个小文件从零映射。如果只映射其中一段，[Python mmap](https://docs.python.org/3.12/library/mmap.html) 的 `offset` 要满足系统的 `ALLOCATIONGRANULARITY`。可以把目标文件偏移向下取整到该粒度，映射长度补上差额，再在映射内跳过差额。GGUF 的数据对齐并不会自动满足这个条件。

## 该从哪一处改起

{{fig:checkpoint-loading-strategies|vLLM v0.35.0 中的文件读取策略、预分片加载器和进程间映射。先查实际生效的路径。}}

读分片有明显等待，先对照[共享存储与预取]({{base}}/project/ai-servers/storage-io/)。若磁盘忙时 GPU 同步在等数据，观察预取是否缩短缺页停顿。若磁盘一直空闲，拷卡队列始终不空，继续加盘大概收效甚微。若映射的是另一个常驻进程的设备权重，如 `ipc_cache`，要追问外部进程何时加载、占了多少显存。把成本搬到请求发生之前很有用，却不能从整机容量账里扣掉。

用三次对照分离影响。第一次用新进程、已确认未缓存的权重和独立的编译缓存目录。第二次仍用新进程和另一个空编译缓存目录，保留权重页缓存。第三次恢复第二次的编译目录。固定模型快照、拓扑、图捕获规格和请求。每种状态都做多次独立重复，记录实际读取字节、加载段耗时、编译命中日志和最晚就绪进程。若无法证明缓存状态，记录为未知。新进程不等于冷系统。

## 用户到底等了多久

设服务从时刻 0 拉起，时刻 35.28 秒开始接流量。请求在第 30 秒就到了网关并等到服务就绪，之后额外排队 120 毫秒，再用 180 毫秒拿到第一段可见内容。用户等待 5.58 秒。若同样请求在第 36 秒才到，在后续两项不变的前提下只等 0.30 秒。这里用同一时钟计算，后两项都不包含等待就绪的时间。

实测时把下面三笔时间并排保留。若网关提前发响应头、心跳或只含角色的事件，第一笔时间可以很短，后两笔仍很长。

| 观察点 | 起止事件 | 能回答的问题 |
| --- | --- | --- |
| HTTP 首字节 | 客户端发出请求到收到响应首字节 | 网络和网关多久有响应 |
| 首个生成词元 | 从引擎接收请求到生成首个词元 | 模型侧等待与首轮计算要多久 |
| 首段可见内容 | 客户端发出请求到界面首次显示有效正文 | 用户实际等多久才开始读 |

补记网关接收、转发和服务就绪事件，按请求标识关联。没有校准的跨机时钟不要直接相减。用同一客户端的单调时钟验收用户等待，把服务内部各段用于归因。若长请求在开始排队前已经超时，仍把它算作一次失败。只统计重启后成功接入的用户，冷启动的影响会被系统性低估。

## 接下一页

权重加载是一次性的开销；KV cache 的搬运是每个请求都可能发生的开销。[KV cache 卸载走哪条路]({{base}}/project/ai-servers/kv-offload-path/) 讲主机内存、SSD 与远端存储三条路怎么选。
