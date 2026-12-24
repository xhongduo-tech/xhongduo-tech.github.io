---
title: NVIDIA 服务器形态：HGX、DGX 与整机柜方案
summary: HGX 是 NVIDIA 卖给 OEM 的 8 卡 NVLink 基板，DGX 是 NVIDIA 验证过的整机与软件栈，NVL72 把互联域从 8 卡扩到 72 卡；选型先问「域有多大」，再看机箱。
points:
  - HGX 与 DGX 的定位差别
  - 整机柜方案的形态与互联
  - 常见配置与适用场景
src: "[NVIDIA HGX 平台](https://www.nvidia.com/en-us/data-center/hgx/) · [NVIDIA DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [NVIDIA DGX B200 数据表](https://resources.nvidia.com/en-us-dgx-software/dgx-b200-datasheet) · [NVIDIA GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) · [NVIDIA DGX Station](https://www.nvidia.com/en-us/products/workstations/dgx-station) · [NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/ascend-servers, ai-servers/edge-workstations, ai-servers/nvlink-nvswitch, ai-servers/power-cooling, inference-deployment/nvidia-single, ai-servers/other-accelerators]
tags: [NVIDIA, HGX, DGX, NVL72, 整机柜]
---

## 同一个采购需求，三个不同的答案

假设你要买「一台 8 卡 B200 服务器」。同一个需求会收到三种答案：服务器厂商给你一台装好 HGX B200 基板的整机；NVIDIA 的销售给你一台 DGX B200；而做大规模推理的人会反问：为什么不是整柜的 GB300 NVL72？

三种答案并不冲突，它们卖的东西不同：**HGX 卖基板，DGX 卖验证过的整机与软件栈，NVL72 卖一个 72 卡的大互联域**。这一页按「形态 → 互联 → 适用场景」把三者拆开，最后给出拿显存和带宽数字做判断的方法。

{{fig:nvidia-servers-form-factors|三种交付形态各自负责什么：基板由 NVIDIA 做，整机由 OEM 或 NVIDIA 做，整机柜把互联域做到 72 卡。}}

## HGX 与 DGX：同一种基板，两种交付边界

HGX 是 NVIDIA 卖给服务器厂商的 8 卡 SXM 基板。HGX 页面写得很直白：它在「单块基板上集成八颗 Rubin、Blackwell 或 Blackwell Ultra SXM」，而 CPU 与内存规格「由 OEM 决定」。也就是说，GPU、NVSwitch 与 NVLink 互联是 NVIDIA 的，CPU、内存、网卡、盘位、机箱、电源、散热全由 OEM 选。

DGX 则是 NVIDIA 自己组装、验证并带软件栈的整机。以 DGX B200 为例：8 颗 Blackwell GPU、合计 1.44 TB HBM3e、64 TB/s 的 HBM 带宽、14.4 TB/s 的 GPU 间全互联带宽；NVIDIA 称它相对 DGX H100 训练快 3 倍、推理快 15 倍。关键不是「快多少倍」，而是这些数字成组出现：1.44 TB = 8 × 180 GB，64 TB/s = 8 × 8 TB/s，14.4 TB/s = 8 × 1.8 TB/s（NVLink 5 每卡双向带宽）。

{{fig:nvidia-servers-hgx-dgx|同一块 8 卡基板上，HGX 与 DGX 的边界差别：前者把 CPU、网卡、机箱留给 OEM，后者由 NVIDIA 定死。}}

| 维度 | HGX（基板给 OEM） | DGX（NVIDIA 整机） |
| --- | --- | --- |
| GPU 与互联 | NVIDIA 提供 8 卡基板 | 同一代基板，整机集成 |
| CPU / 内存 | OEM 自选（x86 或 Vera） | NVIDIA 指定配置 |
| 网卡 / 本地盘 | OEM 自选 400/800G 与盘位 | NVIDIA 预配置并验证 |
| 机箱 / 供电 | OEM 自选风冷或液冷 | NVIDIA 整机（如 DGX B200） |
| 软件与运维 | 用户自装 | 驱动、容器、Mission Control |

选择逻辑并不复杂：

- **要多家比价、已有服务器运维体系、要异构配置**（大内存、多盘、特定网卡）→ 买 HGX 机型。
- **要开箱即用、要原厂软件栈与统一固件、要按 SuperPOD 蓝图扩展** → 买 DGX。
- **代价要提前认**：HGX 机型之间差异大（网卡、供电、风扇策略、PCIe 拓扑），出问题先要分清是 NVIDIA 的部分还是 OEM 的部分；DGX 的溢价买的是一致性与支持。

## 带宽阶梯：跨机通信贵在哪

一台机器里，每个 GPU 看到几条带宽完全不同的路径：HBM 是 8 TB/s 量级，NVLink 5 是每卡 1.8 TB/s 双向，PCIe Gen5 x16 是单向 64 GB/s，400G 网卡是 50 GB/s，800G 是 100 GB/s。它们写在一张图上，才能看出为什么「张量并行放机内、流水线并行放机间」不是习惯，而是算术。

{{fig:nvidia-servers-bandwidth-ladder|每 GPU 的带宽阶梯：NVLink 5 是 400G 网卡的 36 倍、是 HBM 的 1/4.4；跨机通信贵在这道台阶上。}}

$$\text{搬运时间} = \frac{\text{字节数}}{\text{有效带宽}}$$

把这条式子代进去：一个 1 GiB 的张量走 NVLink 是 0.6 ms 量级，走 400G 网卡是 20 ms 量级，差 30 多倍。所以「跨机一次集合通信」的成本，往往等于「机内做几十次」。

```python
paths = {
    "NVLink 5（单 GPU，双向）": 1800,
    "800G 网卡（单口）": 100,
    "PCIe Gen5 x16（单向）": 64,
    "400G 网卡（单口）": 50,
    "NVMe Gen5（单盘）": 14,
}
hbm = 8000
for k, v in paths.items():
    print(f"{k}: {v} GB/s，是 HBM 的 1/{hbm / v:.1f}，是 NVLink 的 1/{1800 / v:.1f}")
print()
size_mb = 1024  # 1 GiB 近似为 1024 MB
for k in ("NVLink 5（单 GPU，双向）", "800G 网卡（单口）", "400G 网卡（单口）", "NVMe Gen5（单盘）"):
    print(f"搬运 1 GiB 走 {k}: {size_mb / paths[k]:.1f} ms（按标称峰值，忽略协议与延迟开销）")
```

```output
NVLink 5（单 GPU，双向）: 1800 GB/s，是 HBM 的 1/4.4，是 NVLink 的 1/1.0
800G 网卡（单口）: 100 GB/s，是 HBM 的 1/80.0，是 NVLink 的 1/18.0
PCIe Gen5 x16（单向）: 64 GB/s，是 HBM 的 1/125.0，是 NVLink 的 1/28.1
400G 网卡（单口）: 50 GB/s，是 HBM 的 1/160.0，是 NVLink 的 1/36.0
NVMe Gen5（单盘）: 14 GB/s，是 HBM 的 1/571.4，是 NVLink 的 1/128.6

搬运 1 GiB 走 NVLink 5（单 GPU，双向）: 0.6 ms（按标称峰值，忽略协议与延迟开销）
搬运 1 GiB 走 800G 网卡（单口）: 10.2 ms（按标称峰值，忽略协议与延迟开销）
搬运 1 GiB 走 400G 网卡（单口）: 20.5 ms（按标称峰值，忽略协议与延迟开销）
搬运 1 GiB 走 NVMe Gen5（单盘）: 73.1 ms（按标称峰值，忽略协议与延迟开销）
```

!!! warning "不要把「标称带宽」当「实测带宽」"
    上面的毫秒数是按峰值算的下界。真实的集合通信还要加上启动延迟、协议开销、争用与同步；网卡跑 400G 不代表应用能拿到 50 GB/s。做容量规划时，机间带宽按峰值的 60%–80% 估更稳妥（量级估计）。

## 整机柜：把互联域从 8 卡扩到 72 卡

GB300 NVL72 是 NVIDIA 面向推理的整机柜方案。NVIDIA 页面给出的基本盘：**72 颗 Blackwell Ultra GPU 与 36 颗 Grace CPU，完全液冷**，每颗 GPU 配 800 Gb/s 的 ConnectX-8（即每 GPU 100 GB/s 的 scale-out 带宽）；相较 Blackwell，密集 FP4 算力 1.5 倍、注意力 2 倍。

把整柜的数字算出来，就能理解「整机柜」到底改了什么：

```python
gpus, hbm_gb, nvlink_tb_s = 72, 288, 1.8
hbm_tb = gpus * hbm_gb / 1000
hbm_tib = gpus * hbm_gb * 1e9 / 1024**4
nvlink_total = gpus * nvlink_tb_s
print(f"整柜 HBM: {hbm_tb:.1f} TB（十进制） = {hbm_tib:.1f} TiB")
print(f"整柜 NVLink 聚合: {nvlink_total:.1f} TB/s（{gpus} × {nvlink_tb_s} TB/s）")
print(f"每 GPU scale-out: {800 / 8:.0f} GB/s，是 NVLink 的 1/{nvlink_tb_s * 1000 / 100:.0f}")
```

```output
整柜 HBM: 20.7 TB（十进制） = 18.9 TiB
整柜 NVLink 聚合: 129.6 TB/s（72 × 1.8 TB/s）
每 GPU scale-out: 100 GB/s，是 NVLink 的 1/18
```

算出来的 20.7 TB（18.9 TiB）HBM 与 129.6 TB/s 的 NVLink 聚合带宽，正是 NVIDIA 公开材料里「约 20 TB HBM、130 TB/s NVLink」的来源；公开材料还提到整柜约 40 TB 的「快速内存」（Grace 侧 LPDDR5X 加上 HBM 统一编址）。这几个数字互相印证，也说明了一件事：**整机柜不是把 9 台 8 卡服务器塞进一个柜子，而是把 72 颗 GPU 变成一个 NVLink 域。**

{{fig:nvidia-servers-generations|容量与带宽同比例放大：DGX B200 的 1.44 TB / 14.4 TB/s，GB300 NVL72 的 20 TB / 130 TB/s，以及 HGX Rubin NVL8 的推算值。}}

迭代改进点：

- **8 卡时代（H100/B200）**：NVLink 域是 8 卡，训练与大规模推理靠 400G InfiniBand 做 scale-out，张量并行的上限就是 8 卡。
- **NVL72（2025–2026）**：域变成 72 卡。MoE 的专家并行 all-to-all、长上下文把 KV 摊到几十张卡、PD 分离把预填充与解码放在一个柜内——这些优化不再受「只有 8 卡能直连」的限制。
- **两条线并行**：2026 年的 HGX Rubin NVL8 仍在做厚 8 卡域——NVLink 6、每系统 400 PFLOPS NVFP4、130 TB/s 显存带宽、24 TB/s NVLink 交换带宽；NVIDIA 称相对 HGX B200 有 1.4 倍 HBM 容量与 1.7 倍 NVLink 带宽。需要 72 卡的买整柜，需要标准化 8 卡的买 HGX/DGX。

代价同样清楚：

- **液冷与机柜级供电**：整机柜要按柜交付、按柜供电散热（量级为数十到上百千瓦一柜，具体看配置），普通托管机房未必承接得了。
- **故障域变大**：72 卡是一个域，一台整柜的运维粒度与单机不同；液冷管路、背板 NVSwitch 都是新对象。
- **小模型用不上**：8B 级模型 8 卡就放得下，买 NVL72 等于为用不到的域付钱。

## 桌面与端侧：DGX Station 与 DGX Spark

NVIDIA 把同一套架构缩到桌面两端：DGX Station 用 GB300 Grace Blackwell Ultra 桌面超级芯片，给出 748 GB 一致性内存、最高 20 PFLOPS 算力，官方称可跑最高 1 万亿参数的模型；DGX Spark 用 GB10 超级芯片，128 GB 统一内存、最高 1 PFLOPS FP4，支持最多 4 台通过 ConnectX 组小集群。它们解的是「没有机房也想开发与验证」的问题，不是「替代数据中心」。

{{fig:nvidia-servers-scenario|按场景选形态：8 卡域放得下就走 HGX/DGX，放不下才上整机柜或 SuperPOD，桌面开发走 Station/Spark。}}

另一个容易忽略的规格是每 GPU 的网卡：HGX B200 的常见参考配置是每 GPU 一张 400G 网卡，而 HGX B300 的基板配套每 GPU 800G 的 ConnectX-8。同一代 GPU 换不同网卡，机间带宽差一倍，训练与专家并行的吞吐都跟着变。所以看一台 HGX 整机的规格表，不能只看 GPU 那一栏，还要看网卡那一栏。

## 常见配置与适用场景

| 形态 | 互联域 | 显存 / 内存 | 典型场景 | 主要代价 |
| --- | --- | --- | --- | --- |
| HGX B200 8 卡 | 8 卡 NVLink 5 | 1.44 TB HBM3e | 单机推理、微调、OEM 定制 | OEM 差异自己消化 |
| DGX B200 | 8 卡 NVLink 5 | 1.44 TB，64 TB/s | 企业一体机、SuperPOD 单元 | 整机溢价 |
| GB300 NVL72 | 72 卡 NVLink 5 | 整柜 20 TB HBM3e | 大 MoE 推理、长上下文、PD 分离 | 液冷、整柜供电 |
| HGX Rubin NVL8 | 8 卡 NVLink 6 | 约 2 TB（按官方 1.4 倍容量推算） | 已全面量产的下一代 8 卡域 | 新平台，生态仍在铺开 |
| DGX Station / Spark | 单机 | 748 GB / 128 GB | 桌面开发、验证、小模型 | 带宽与算力有限 |

## 组网与 SuperPOD：8 卡域之外的第二本账

买 8 卡 HGX/DGX 只是第一层决定。机间网络才是把多台机器连成集群的另一本账：DGX SuperPOD 用 8 卡 DGX 做计算单元、InfiniBand 做 scale-out、按蓝图组网。NVIDIA 的 B200 参考架构文档重点给出 4 个 SU、128 个节点、1,024 张 GPU 的配置，并给出扩展表：2 SU = 64 节点 / 512 GPU、16 SU = 512 节点 / 4,096 GPU、64 SU = 2,048 节点 / 16,384 GPU，每 GPU 配 400G InfiniBand。**表里的 4,096 是 GPU 数，不是机器台数**——换算成 8 卡节点是 512 台。

NVLink 是点对点链路，8 张卡两两直连需要 28 组链路；HGX 基板用 NVSwitch 把 8 张卡做成全互联（任意两卡一跳可达），这就是规格表里强调「8 卡 Fullmesh / all-to-all 14.4 TB/s」的原因——跨出这个基板，就只能走网卡。

对推理集群来说，机间网络决定的是「跨机并行能做到什么程度」：张量并行留在 8 卡域里，跨机做流水线并行与专家并行（EP）时，all-to-all 的流量对网卡与交换机提出完全不同的要求。一组量级：每 GPU 400G（50 GB/s）时，一次 1 GiB 的传送要约 20 ms，而机内 NVLink 5（每卡双向 1.8 TB/s）是 0.6 ms。

## 常见误区

1. **把 HGX 当成整机型号**——它是一块卖给 OEM 的基板；你买到的整机叫「某厂商 HGX B200 服务器」，质量取决于 OEM 的网卡、供电与散热。
2. **只比单卡算力，不看域大小**——同一个 B200，8 卡域和 72 卡域能跑的并行策略完全不同；域的大小决定了你能不能用专家并行、长上下文要不要跨机。
3. **以为 NVL72 对任何推理都更快**——小模型、小并发时，8 卡 HGX 足够；整柜方案的液冷与供电成本只有在大模型、高吞吐下才摊得薄。
4. **忽略每张 GPU 的 scale-out 网卡**——整机柜每 GPU 配 800 Gb/s 的 ConnectX-8；跨柜、跨机仍然要走 InfiniBand/以太网，机间网络是另一本账。

## 接下一页

NVIDIA 的路线是「单卡够强，再把域做大」。昇腾走的是另一条路：单芯片指标低一截，但用灵衢总线把 384 张、1024 张卡连成一个域——见[昇腾服务器形态]({{base}}/project/ai-servers/ascend-servers/)。想弄清 NVLink 与 NVSwitch 的机制，回到[NVLink 与 NVSwitch]({{base}}/project/ai-servers/nvlink-nvswitch/)。

---

**来源与核对**：HGX 定位、Rubin 参数来自 NVIDIA HGX 平台页（2026-12-23 访问）；DGX B200 的 1.44 TB / 64 TB/s / 14.4 TB/s 来自 NVIDIA DGX B200 产品页与数据表；GB300 NVL72 的 GPU/CPU 数量、液冷、ConnectX-8 800 Gb/s 来自 NVIDIA GB300 NVL72 页；整柜 20 TB HBM、约 130 TB/s NVLink、约 40 TB 快速内存为 NVIDIA 公开材料数值（部分经第三方转载核对）；HGX Rubin NVL8 的 2 TB / 24 TB/s 是按 NVIDIA 给出的 1.4 倍 / 1.7 倍推算，已在图中标注。DGX Station 与 DGX Spark 数值来自各自产品页。
