---
title: 供电与散热：功率、液冷与机柜
summary: 单卡 0.4–1 kW、单机 5–20 kW、单柜约 120 kW：功率每上一个台阶，供电从机内 PSU 变成机柜母排，散热从风冷变成冷板液冷；机柜功率上限直接决定能放多少卡。
points:
  - 单卡、单柜功率的量级
  - 风冷与液冷的分界
  - 供电与散热怎样限制算力密度
src: "[NVIDIA HGX H100/H200/B200 组件与规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [NVIDIA DGX GB 机架用户指南（硬件）](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) · [NVIDIA DGX B200 用户指南](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) · [华为 Atlas 800I A2 规格](https://www.hiascend.com/hardware/ai-server?tag=800A2) · [华为 Atlas 800T A2 维护与服务指南](https://support.huawei.cn/enterprise/zh/doc/EDOC1100317204/667a2ac8) · [NVIDIA Grace CPU](https://www.nvidia.cn/data-center/grace-cpu-superchip/)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, ai-servers/ascend-servers, ai-servers/nvidia-servers, ai-servers/server-anatomy, ai-servers/procurement]
tags: [功耗, 液冷, 机柜, PSU, PUE]
---

## 先算一笔功率账

把一个机柜塞满算力的过程，就是功率不断撞天花板的过程。按公开规格列出几个台阶：

- **单卡**：昇腾 910B 最大功耗 400 W（华为 Atlas 800T A2 维护指南）；H100 PCIe 标称 350 W、H100 SXM 标称约 700 W（NVIDIA 产品资料）；H200 NVL 600 W（NVIDIA 开发者博客）；B200 在 HGX 上每 GPU 可配置至 1 kW（NVIDIA HGX 参考架构文档）。
- **单机**：Atlas 800I A2 是 8 颗 910B，单看 NPU 就是 3.2 kW，整机配 4 个 2.6 kW 电源（2+2 冗余，输入 200–240 V AC 或 240 V DC，风冷）；DGX B200 是 8 张 1 kW 的 B200（GPU 合计 8 kW），整机配 6 个 3.3 kW 电源，输入容量 19.8 kW。
- **单柜**：GB200 NVL72 把 72 张 B200 与 36 颗 Grace 装进一个机柜，NVIDIA DGX GB 机架用户指南写明**整柜功耗约 120 kW**：8 个电源架，每个电源架 6 个 5.5 kW 风冷 PSU，N+N 冗余，每架输入 33 kW；电源架把交流转成 50–51 V 直流，经母排（bus bar）分到 18 个 1RU 计算托盘（每托盘 2 Grace + 4 Blackwell）和 9 个 NVLink 交换托盘。

{{fig:power-cooling-power-ladder|功率台阶（对数刻度）：从 910B 单卡 0.4 kW 到 NVL72 单柜约 120 kW，跨两个半数量级；PSU 输入容量总比 GPU 功耗高一大截，因为要留冗余。}}

除了加速卡，其他部件的功耗也要计入：两颗 Xeon 8480C 的 TDP 各 350 W（Intel 规格页）；NVIDIA 对比 Grace C1（140–250 W）与同类 x86 平台（普遍超过 400 W）时也把 CPU+内存功耗算在一起；400G 光模块每个约 10–15 W 量级（量级估计）；风冷机箱的风扇墙在满载时几十到上百瓦（量级估计）。做配电规划时**不能只把 GPU 的 TDP 加起来**，要看整机电源的输入容量。

## 为什么 1 kW 的卡风冷会吃力

空气带走热量靠的是把空气加热：1 m³ 空气约 1.2 kg、比热约 1.005 kJ/(kg·K)，升高 10 K 只能带走约 12 kJ，也就是 1 m³/s 的风量带走约 12 kW。按这个数，8 kW 的 GPU 热量在 ΔT=10 K 下需要约 0.67 m³/s，即约 2,400 m³/h 的风量——这还只是 GPU，没算 CPU、内存和电源。风量、风压、噪声和机柜热回流会同时恶化，这就是高功率密度卡的风冷上限。

{{fig:power-cooling-air-vs-liquid|风冷靠空气把热带到机房空调，液冷靠冷板把热量直接交给冷却液；两者在中途的换热环节数量不同。}}

现实里的分界（量级估计，各家机房条件不同）：

- **风冷机柜**常见 10–30 kW。Atlas 800I A2 是 8×400 W 的 4U 风冷服务器，工作温度 5–35℃，8 个风扇模组 N+1 冗余，说明 400 W 级卡用风冷完全成立。
- **风冷的尽头**在 600 W–1 kW 级单卡：H200 NVL 用双槽 PCIe 形态与 600 W TGP 仍面向风冷机架（NVIDIA 博客），但 8 张 1 kW 的卡加其他部件已到单机 20 kW 量级，单柜放两台就是 40 kW，风冷已经吃力。
- **冷板液冷**：NVIDIA DGX GB 用户指南里，计算托盘由冷却液经机柜 manifold 上下循环，冷板直接贴在 CPU 与 GPU 上；内存、网卡、电源这些部件仍用风冷；机柜带漏液检测。冷板路线的关键收益是把散热从「机柜空气」转到「液体」，导热路径更短、热阻更低，单柜才能做到约 120 kW。

## 冷却液带走 1 kW 要多少流量

液体的体积热容约为 4.18 MJ/(m³·K)，空气约 1.2 kJ/(m³·K)，差约 3,500 倍。热平衡公式是：

$$F = \frac{P}{c \cdot \rho \cdot \Delta T}$$

其中 $c$ 是比热（kJ/(kg·K)）、$\rho$ 是密度（kg/L）、$\Delta T$ 是供回液温差（K）。代入水的 $c = 4.18$、$\rho \approx 1$：

- 1 kW 在 ΔT = 10 K 时约 1.43 L/min；
- 120 kW 在 ΔT = 10 K 时约 172 L/min，ΔT = 20 K 时约 86 L/min。

{{fig:power-cooling-thermal-flow|流量与温差：整柜 120 kW 在 ΔT=10 K 时需要约 172 L/min；ΔT 提到 20 K 流量减半，但芯片侧温差余量更小。}}

ΔT 不是可以随便拉大的：芯片结温到冷却液之间要经过冷板热阻，ΔT 越小流量越大、CDU 泵功越高；ΔT 越大冷板进出口温差越大，冷板换热面积或流量要跟着加。实际设计要按 CDU 与冷板厂商的曲线留余量，上面的数字只是热平衡下限。

## 供电：从机内 PSU 到机柜直流母排

两种供电架构在两代机器上都能看到：

- **机内 PSU**：Atlas 800I A2 用 4 个 2.6 kW 热插拔电源（2+2 冗余）；DGX B200 用 6 个 3.3 kW 电源；DGX H100/H200 用 6 个电源、4+2 冗余。NVIDIA 文档还写明降级行为：三路失电时系统仍能运行但性能降低——供电冗余不只是防宕机，也决定降级后的算力。
- **机柜级电源架 + 直流母排**：GB200 NVL72 用 8 个电源架，每个 6 个 5.5 kW PSU，输出 50–51 V 直流，经母排分给所有托盘；每架输入 33 kW，8 架合计 264 kW 输入容量，而整柜功耗约 120 kW——这个 2.2 倍余量就是 N+N 冗加（半数的电源架就能扛整柜）。

为什么要把电压抬到 50 V 左右？同样 120 kW，12 V 下母线电流是 10,000 A，50.5 V 下只有约 2,376 A。按 $P_{\text{loss}} = I^2 R$，电流降到约 1/4.2，线上损耗降到约 1/17.6——公开资料显示 OCP ORv3 等机柜规范同样以 48 V 为母线电压，这就是高压直流母排成为高密度机柜主流方案的原因。

## 功率怎样限制算力密度

{{fig:power-cooling-rack-budget|同样的机柜、不同的散热方式：15 kW 风冷柜大约放 3 台 8 卡机（24 张 400 W 卡）；约 120 kW 的液冷柜装下 72 张 B200 与 36 颗 Grace。}}

把功率账换算成卡数：

- 风冷柜 15 kW，按 8×910B 的整机 5 kW 量级算，约 3 台 = 24 张 400 W 卡；
- 液冷柜约 120 kW，装 72 张 B200 与 36 颗 Grace，折算每个 GPU 卡位约 1.67 kW（含 CPU 与交换机分摊）；
- 再乘 PUE：PUE 1.3 时 120 kW IT 负载对应约 156 kW 设施侧功率，1 MW 进线大约带 6 个这样的柜子。

反过来，也可以看「每瓦买到多少显存带宽」：H200 4.8 TB/s ÷ 700 W ≈ 6.9 GB/s per W，H100 约 4.8，B200 8.0，昇腾 910B 4.0。同样功耗下带宽更高的卡，在带宽受限的解码阶段更划算——这和第 2 页的容量/带宽配比是同一件事的两个视角。

## 自己算一遍

```python
P = 120e3  # W，GB200 NVL72 整柜约 120 kW（NVIDIA DGX GB 用户指南）
for v in (12.0, 50.5):
    print(f"{v:4.1f} V 下母线电流 {P/v:7.0f} A")
print(f"12 V 对 50.5 V 的线损比（同功率同导线）: {(12/50.5)**2:.3f} 倍")

rho_air, cp_air = 1.2, 1.005e3              # kg/m³, J/(kg·K)
q_air = rho_air * cp_air * 10               # 1 m³/s 空气升温 10 K 带走的热（W）
m3s = 8e3 / q_air
print(f"空气 1 m³/s、ΔT=10 K 带走 {q_air/1e3:.1f} kW")
print(f"带走 8 kW GPU 热量需要 {m3s:.2f} m³/s ≈ {m3s*3600:.0f} m³/h")

c_water, rho_water = 4.18, 1.0              # kJ/(kg·K), kg/L
for kw in (1, 120):
    print(f"{kw:3d} kW @ΔT=10 K: {kw/(c_water*rho_water*10)*60:6.1f} L/min")

for name, bw_tbs, watt in [("H100 SXM", 3.35, 700), ("H200 SXM", 4.8, 700), ("B200", 8.0, 1000), ("昇腾 910B", 1.6, 400)]:
    print(f"{name}: {bw_tbs*1000/watt:.1f} GB/s per W")
```

```output
12.0 V 下母线电流   10000 A
50.5 V 下母线电流    2376 A
12 V 对 50.5 V 的线损比（同功率同导线）: 0.056 倍
空气 1 m³/s、ΔT=10 K 带走 12.1 kW
带走 8 kW GPU 热量需要 0.66 m³/s ≈ 2388 m³/h
  1 kW @ΔT=10 K:    1.4 L/min
120 kW @ΔT=10 K:  172.2 L/min
H100 SXM: 4.8 GB/s per W
H200 SXM: 6.9 GB/s per W
B200: 8.0 GB/s per W
昇腾 910B: 4.0 GB/s per W
```

结果对照前面的估算：50.5 V 下母线电流约 2,376 A；风冷 8 kW 需要约 2,390 m³/h 的风量；液冷 120 kW 只需约 172 L/min 的流量。**风量与流量差着三个数量级，这就是液冷能把机柜功率推上去的根本原因**。

## 可运维性：液冷机房要盯什么

液冷把散热问题从「风扇够不够快」变成了一套水路系统，运维要跟着变：

- **漏液检测**：NVIDIA DGX GB 用户指南明确有机柜级漏液检测，用来保护设备与数据；快接头、盲插对振动与重复插拔寿命的要求比风冷高。
- **二次侧水质与过滤**：冷却液的电导率、菌落、过滤精度与更换周期属于常见运维项（不同厂商手册口径不同，常见做法）。
- **流量、压差与温度**：供回液温度与 ΔT、每托盘流量、CDU 泵状态；流量下降会先表现为芯片温度与降频，再表现为 ITL 变长。
- **冗余设计**：电源 N+N / 4+2、风扇 N+1（Atlas 800I A2 是 8 风扇 N+1）、CDU 泵冗余（常见做法）。降级后不是「还能跑」，而是「降功率跑」——NVIDIA 对 DGX PSU 失电的说明就是如此。
- **风冷机房**：进风温度（Atlas 800I A2 规格 5–35℃）、滤网压差、风扇转速与噪声、机柜前后温差与热回流。

<details class="deep" markdown="1">
<summary>液冷不止一种：冷板、浸没与两相</summary>

数据中心液冷常见三条路线：冷板式（冷板直接贴在 GPU/CPU 盖板上，内存与网卡仍走风冷，GB200 NVL72 属于这条）、浸没式单相（整机浸在绝缘冷却液中靠对流换热）、浸没式两相（靠液体沸腾吸热、蒸汽冷凝回收）。冷板对现有服务器形态改动最小，成了高功率 GPU 机柜的主流；浸没式换热能力更强，但维护流程、工质与机柜承重都要重新设计。本页的 120 kW 与 172 L/min 是冷板方案的公开数字，换方案要按厂商规格重新算流量与 ΔT。

</details>

## 常见误区

1. **按 GPU 的 TDP 总和配电源**。漏了 CPU、内存、网卡、风扇和电源自身损耗；正确口径是整机 PSU 输入容量。
2. **把 120 kW 的柜子放进按 15 kW 规划的机柜排**。配电、承重、消防与制冷回路都要重做；高密度柜通常要单独规划列头柜与 CDU。
3. **只看 PUE 不看局部热点**。PUE 是机房级平均，机柜内进风温度和 GPU 结温才是降频的直接原因。
4. **忽略液冷二次侧**。冷板不是接上水就完了，CDU、水质、流量、漏液检测都属于可用性的一部分。
5. **拿 TDP 当日常功耗**。推理 GPU 多数时间不满载，但机房必须按峰值配供电与散热；做电费账要按实测利用率。

## 下一步

单机的供电与散热看完了，下一组进入互联——为什么机内的卡间通信比机间便宜一个量级：[NVLink 与 NVSwitch]({{base}}/project/ai-servers/nvlink-nvswitch/)；想看整机形态怎么选，转到 [NVIDIA 服务器形态]({{base}}/project/ai-servers/nvidia-servers/) 与 [昇腾服务器形态]({{base}}/project/ai-servers/ascend-servers/)。
