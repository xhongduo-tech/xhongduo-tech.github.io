---
title: InfiniBand 与 RoCE：机间怎么连
summary: 用 2 MiB 块和 4 GiB 整段算清协议效率、分块提交、端口并行与尾时延。对照 Mooncake 论文的测试条件，检查什么情况下八口标称带宽只能用上一部分。
src: "[RoCE 有损与无损配置](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-57/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/) · [NCCL 多网卡与 rail](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) · [QM97XX 说明](https://networking-docs.nvidia.com/qm97x0hw/introduction) · [Q32xx、Q34xx 手册](https://docs.nvidia.com/nvidia-q32xx-and-q34xx-xdr-800gb-s-infiniband-switch-systems-user-manual.pdf) · [Mooncake FAST 2025 第 5.4.1 节](https://www.usenix.org/system/files/fast25-qin.pdf) · [NIXL 连接器](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/nixl_connector_usage.md)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/nvlink-nvswitch, ai-servers/pcie-cxl, ai-servers/topology-cost, ai-servers/ascend-interconnect, llm-inference/pd-transport, inference-deployment/nvidia-multi, llm-inference/parallel-comm]
tags: [InfiniBand, RoCE, RDMA, 机间网络]
points:
  - 两种方案的差别与取舍
  - 交换机、网卡与线缆
  - 延迟与带宽的量级
---

## 跨出机箱之后：一次跨机 all-reduce 贵多少

沿用上一页的 64 MiB 逻辑输入。8 卡标准环按 450 GB/s 算，纯传输项约 0.26 ms。换成两台各 8 张卡的机器，每台配置八个 400 Gb/s 网络端口，合计单向标称 400 GB/s。若一次归约只用一个环，环上最慢的跨机边只能使用一个 400G 端口，单向上限就只有 50 GB/s。

按 16 个 rank、各通信步同步推进估算，传输项为 $2(16-1)/16\times 67108864/(50\times10^9)$ 秒，约 2.52 ms。80 层各两次，合计约 403 ms。变化同时来自 rank 数和带宽，不能把这个比值当作纯粹的跨机损耗。

实际集合库可能使用并行通道、不同网卡或分层归约。先记录通信组、每个端口吞吐和算法，再用[通信验收]({{base}}/project/ai-servers/collective-audit/)的方法测整条尺寸曲线。

## 两种方案：同一套 RDMA 语义，两种承载方式

InfiniBand（IB）提供专用链路、交换与传输机制，信用流控让发送端根据接收缓冲余量推进。RoCEv2 将 RDMA 传输语义承载在 UDP/IP 与以太网上。上层都可通过 Verbs 等接口注册内存、提交操作和收取完成事件。具体走哪条数据路径，还取决于网卡、驱动与通信库。

{{fig:infiniband-roce-stack|两种承载方式的简化示意。可靠连接 RC 和不可靠数据报 UD 的保证不同。以太网的流控配置也不能替代传输层语义。}}

| 验收项 | InfiniBand | RoCEv2 |
| --- | --- | --- |
| 配置与路由 | 子网管理、路径与实际协商速率 | IP 路由、MTU、优先级与流量分类 |
| 拥塞 | 信用等待、热点、拥塞反馈 | 核对有损或无损配置，观察 ECN、丢弃及已开启的 PFC |
| 网内归约 | 检查设备与软件是否支持并实际启用 | 按部署的设备能力和库路径核对 |
| 同负载测试 | 小消息、单向大块、多对多与故障恢复 | 使用相同字节数、并发与负载矩阵 |

单凭协议名称不能排出性能和运维成本的次序。先确认流量在目标拓扑上怎么走，再测相同工作负载的尾部。

## 交换机、网卡与线缆

别被「400G/800G」里的 G 骗了：那是 **Gb/s（小写 b，比特）**，换算成字节要除以 8。单口 200 / 400 / 800 Gb/s 分别是 25 / 50 / 100 GB/s 的单向带宽。一台 8 卡机器每卡配一张网卡，整机出口就是：

{{fig:infiniband-roce-tiers|一台 8 卡机器在 HDR / NDR / XDR 三代网卡下的全网卡带宽（单向标称）。}}

例如 NVIDIA QM97XX 系列的 64 个 400G 逻辑端口与 Q3400 系列的 144 个 800G 端口，必须区分端口、线缆和物理光笼。后者可用 72 个 OSFP 笼承载 144 个端口。把 144 × 800 Gb/s 相加得到 115.2 Tb/s 的单向端口速率之和。划给上行互联的端口不能再算一次下行主机容量。

{{fig:infiniband-roce-rail|两个不同节点的同号网卡分别接入同一台交换机。这里画出四条 rail，不画跨 rail 的上行和汇聚层。}}

实际布线可以让节点 A 和 B 的第 k 张网卡接入同一台叶交换机。通信库倾向于让一条环或一棵树尽量沿相同 rail 通信。跨 rail 的转发代价取决于叶脊连接、路由和竞争。先核对端口与 GPU 的对应关系，再判断启用多通道是否能减少最慢边的等待。

## 延迟与带宽的量级

交换机单跳、主机间一次往返、设备间一次完整提交到完成，是三种计时范围。不能把 ping 的往返时间直接填进归约模型。以下只做灵敏度分析，选择单次固定开销为 1、3、5 µs，观察它在通信步数增加时如何放大。

{{fig:infiniband-roce-latency|每步固定开销对 16 卡环的影响。这里改变的是教学输入，不用于给 InfiniBand、RoCE 或 TCP 排名。}}

### 算例一：KV 块的传输时间

取 32 层、8 个 KV 头、头维 128、bf16 的模型，每个位置的全模型 KV 为 $2\times32\times8\times128\times2=128$ KiB。假设传输单元是跨全部层的 16 个位置，则净载荷是 2 MiB。实际连接器可能按层、按 rank 切分或合并多个块。

单口 400G 按 50 GB/s 直接相除，2 MiB 需要 41.94 µs。若持续有效速率为标称的 85%，每次提交另有 3 µs 固定开销，则单次约 52.34 µs。这一差异足以让「50 µs 内完成」从通过变为不通过。

32768 个位置等于 2048 个这样的块，共 4 GiB。整段只付一次固定成本时约 101.06 ms。逐块串行要另付 2047 次，每次 3 µs，多约 6.14 ms。只看块大小无法判断真实开销，还需知道合并粒度和在途深度。

### 算例二：小消息的启动时延

16 卡标准环每次调用有 30 步，假设每层两次、80 层，一共 4800 步。每步固定开销增加 1 µs，这部分合计增加 4.8 ms。树形、多通道与网内归约的步骤不能直接沿用这组数。

## 软件怎么用这些网卡

**vLLM 的预填充与解码分离。** v0.35.0 的 NIXL 单向拉取示例用 `kv_producer` 与 `kv_consumer` 区分预填充和解码。`NixlConnector` 是 `NixlPullConnector` 的兼容名。另有推送与双向复用配置，其角色、并行组和代理要求不同。核对后端实际选择的传输方式、每个端口的计数变化及失败回退，不能只看连接器名称。

**Mooncake 原文复核。** FAST 2025 正式版第 5.4.1 节、图 12 使用并发 64、最小传输粒度 128 KB。传输 40 GB 时，四条 200 Gb/s 链路报告 87 GB/s，相对其 TCP 对照约 2.4 倍。八条 400 Gb/s 链路报告 190 GB/s，相对 TCP 约 4.6 倍。两个倍数不能互换。前者占原始单向端口总和的 87%，后者约 47.5%。这两个比值不足以定位瓶颈，也不能当作单次 2 MiB 传输的有效率。

## 深入：为什么 RoCEv2 的运维比 IB 难

<details class="deep" markdown="1">
<summary>PFC 与 ECN 到底在补什么洞——为什么配错会雪崩？</summary>

InfiniBand 信用流控能限制发送端继续注入数据，但热点仍会引发等待。RoCEv2 可以有不同网络配置。以 Cumulus Linux 文档为例，有损与无损模式都有对应设置。PFC 按优先级暂停上游发送，ECN 标记配合端点反馈与拥塞控制调节速率。暂停、标记和实际丢包是不同事件，不能互相代替。

遇到慢请求，先按同一时间窗对齐应用的完成时间、网卡重传、交换机队列、ECN 和相关优先级的暂停时长。若只有某一组目的端受影响，换一组不经过该上行的配对重放。同源同目的均慢时再查端点和共享入口。没有 PFC 帧可能只是配置未启用，不能据此证明没有拥塞。

</details>

## 自己算一遍

```python
KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # 2(K/V) × 32 层 × 8 KV 头 × 128 维 × bf16 = 128 KiB

def xfer_ms(nbytes, bw_gbs, eff=0.85, alpha_us=3.0):
    """点对点搬运：有效带宽取标称的 85%，再加一次启动时延"""
    return nbytes / (bw_gbs * 1e9 * eff) * 1e3 + alpha_us / 1000

print(f"每 token KV = {KV_PER_TOKEN / 1024:.0f} KiB")
for name, bw in [("单口 200GbE", 25), ("单口 400G NDR", 50), ("单口 800G XDR", 100),
                 ("8×400G 整机", 400), ("NVLink 单向", 450)]:
    blk = xfer_ms(16 * KV_PER_TOKEN, bw)
    ask = xfer_ms(32768 * KV_PER_TOKEN, bw)
    print(f"{name:>12} {bw:>3} GB/s: 16-token 块 {blk * 1000:7.1f} µs，32k prompt {ask:6.1f} ms")
for chunks in (1, 8, 2048):
    total = chunks*xfer_ms(32768*KV_PER_TOKEN//chunks, 50)
    print(chunks, "次串行提交，总耗时 ms", round(total, 3))
```

```output
每 token KV = 128 KiB
   单口 200GbE  25 GB/s: 16-token 块   101.7 µs，32k prompt  202.1 ms
 单口 400G NDR  50 GB/s: 16-token 块    52.3 µs，32k prompt  101.1 ms
 单口 800G XDR 100 GB/s: 16-token 块    27.7 µs，32k prompt   50.5 ms
   8×400G 整机 400 GB/s: 16-token 块     9.2 µs，32k prompt   12.6 ms
   NVLink 单向 450 GB/s: 16-token 块     8.5 µs，32k prompt   11.2 ms
1 次串行提交，总耗时 ms 101.061
8 次串行提交，总耗时 ms 101.082
2048 次串行提交，总耗时 ms 107.202
```

本例刻意把固定开销和利用率保持相同。真实短包的效率、提交开销与批量有关。需要同时改变块大小和在途深度，确认改善是来自少提交几次还是链路上有更多在途数据。

## 常见误区

1. **把 400 Gb/s 写成 400 GB/s**：差 8 倍。
2. **用整机标称带宽估一条请求。** 先查实际分流、共享上行和最慢分片。
3. **只检查 PFC 开关。** 还要检查优先级映射、拥塞反馈和热点传播。
4. **只看平均带宽。** 首段已经返回时，残余 KV 等待可能抬高前两段间隔。若网关等待交接再返回首段，才会直接拖慢 TTFT。
5. **以为 IB 的「无损」就没有拥塞**：信用流控避免丢包，但热点链路上的速率下降仍然存在；SHARP 与拓扑排布仍然重要。

## 接下一页

跨机看完了，回到机器里面：GPU 与 CPU、网卡、NVMe 之间那条通用总线是 PCIe，而 CXL 想在它上面加一层「内存语义」。下一页算清 PCIe 代际、CXL 能做什么，以及权重加载和 KV 卸载各走哪条路。
