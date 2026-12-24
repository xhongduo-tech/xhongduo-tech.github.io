---
title: 成本优化：竞价实例、弹性与混部
summary: 推理账单是三个乘数：卡时单价、开机小时、浪费。竞价换单价，但 AWS 文档写明中断通知提前 2 分钟、尽力而为、建议每 5 秒轮询，替代副本若在 120 s 内起不来就会掉容量；弹性被冷启动挡住（示例 384 s，5 分钟突发等于 0 分钟可用）；混部与错峰要在隔离与归因的前提下做。示例组合相对峰值常驻省 47.4%，其中大头来自预留基线与削峰，竞价只占一小块。
points:
  - 竞价实例的风险与用法
  - 弹性伸缩的边界
  - 混部与错峰
src: "[AWS Spot Instance interruptions](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html) · [AWS Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html) · [NVIDIA GPU Operator GPU Sharing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) · [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [vLLM 使用 Kubernetes](https://github.com/vllm-project/vllm/blob/main/docs/deployment/k8s.md) · [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [inference-deployment/cloud-k8s, inference-deployment/cloud-managed, inference-deployment/nvidia-tuning, inference-deployment/acceptance, llm-inference/serving, llm-inference/metrics, llm-inference/benchmarking, ai-servers/sizing, ai-servers/monitoring]
tags: [成本, 竞价实例, Spot, 弹性伸缩, 冷启动, 混部, 错峰, 预留]
---

## 账单先拆成三个乘数

推理服务的月成本可以拆成一条乘法与一条加法：

$$C_{\text{month}} = \sum_{i} P_i \cdot h_i \;+\; C_{\text{storage}} + C_{\text{net}} + C_{\text{ops}}$$

其中 $P_i$ 是第 $i$ 类容量的卡时单价（预留/承诺、按需、竞价各不相同），$h_i$ 是一个月里真正开着的小时数（上限是 730），$C_{\text{storage}}$、$C_{\text{net}}$、$C_{\text{ops}}$ 是存储、网络与人工。优化只有三条路径，对应三个乘数：

{{fig:cloud-cost-levers|三个乘数：降单价（承诺/竞价）、提使用率（混部/错峰）、减浪费（弹性与关闲置）。每招都有代价，且三招互相牵制。}}

- **降单价**：承诺折扣/预留（锁定期内换低价）、竞价实例（拿中断风险换低价）。代价分别是灵活性与可用性。
- **提使用率**：让同样的卡干更多活——批处理填谷、错峰、混部。代价是干扰、排队与隔离成本。
- **减浪费**：按需扩缩、关掉闲置、选对卡型。代价是冷启动与容量不足。

先给一条提醒：各云的计费粒度（按秒、按分钟、按小时）与停机是否计费不同，本页**未逐家核实**，请在动手前查你的云账单规则。下面所有价格与时延数字都是 **示例量级，不是任何厂商的报价或承诺**。

## 竞价实例：便宜的是价格，贵的是中断

云厂商的“可回收便宜算力”在各家的名字不同：AWS 叫 Spot Instances，Google Cloud 叫 Spot VMs，Azure 叫 Spot VMs——模式相近，都是“容量富余时给你，需要时收回”。以 AWS 公开文档为准，可以确认三条事实（[Spot interruptions](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html)、[Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)）：

1. **中断原因**：容量被回收（主要）、价格高于你设的最高价（设了最高价会比不设更频繁被中断）、以及约束（如启动组、可用区组）无法满足。
2. **提前量**：中断通知在停止或终止前 **2 分钟** 发出；若选了休眠（hibernation），休眠立即开始，**不会**有 2 分钟提前警告。
3. **尽力而为**：通知通过 EventBridge 事件与实例元数据提供，文档写明是 **best effort**，并建议 **每 5 秒** 检查一次。

折扣幅度随卡型、区域、时段剧烈波动。行业里“比对按需便宜很多”的说法常见，但具体比例**未核实**，也不该写进预算；示例里我们按 30%–60% 的降价区间做敏感度假设（见后文算例），你应当用实时报价重算。

{{fig:cloud-cost-spot-timeline|一次竞价中断的时间线：0s 收到通知，120s 回收节点；替代的按需节点在 5s 被发现、40s 拉起、120s 加载模型，165s 才可服务——中间 45s 没有容量。}}

把图里的账写成一个等式：

$$T_{\text{replacement}} = T_{\text{detect}} + T_{\text{node}} + T_{\text{load}} + T_{\text{init}}$$

示例中 $T_{\text{detect}}=5$ s、$T_{\text{node}}=40$ s、$T_{\text{load}}=120$ s，替代副本 165 s 就绪，而通知只给 120 s，**缺口 45 s**。结论很直接：

- **在线的 SLO 基线容量不要用竞价兜底**。竞价只能加“裕度副本”：即使它中途消失，按需基线仍能扛住全部流量（可能延迟变差，但不至于 503）。
- **离线批量是竞价的天然用户**：文档向量化、评测、数据合成、批量摘要这类任务可切块、可重试、可断点续跑，中断只会让完成时间变长。

可执行的接入步骤与检查点：

1. **读中断信号**：用云的节点终止处理组件（AWS 上是 EventBridge 事件或实例元数据；其他云有对应机制，名称与字段以你的云文档为准）监听通知，按文档建议 5 秒轮询一次。检查点：人为触发一次通知（或回放事件 JSON），确认处理链路有日志。
2. **给竞价节点池打污点、给批任务加容忍**（示例）：

```yaml
# 只为竞价批处理节点池准备的可调度容忍度（示例）
tolerations:
  - key: workload-tier
    operator: Equal
    value: spot-batch
    effect: NoSchedule
```

3. **收到通知就排水**：cordon 节点、驱逐 Pod（节点终止处理组件通常做这件事，以你的组件版本为准）；把 `terminationGracePeriodSeconds` 设到能覆盖最长在途请求，流式生成长连接不要被一刀切。PDB（见 [K8s 页]({{base}}/project/inference-deployment/cloud-k8s/)）能约束驱逐节奏，但**硬件回收不会等 PDB**，所以仍要留容量余量。
4. **任务幂等与断点续跑**：任务按 chunk 入队，结果与进度写成对象存储里的检查点，带幂等键；重启后从检查点继续，重复 chunk 用幂等键去重。检查点：随机强杀一个节点，恢复后结果不重不漏（抽检）。
5. **准备容量兜底**：竞价容量可能拉不到（文档说 Spot 容量随供需变化）。给按需节点池预留配额与启动模板，节点供给器配置竞价失败时回退到按需节点类（常见做法，以你的供给器能力为准）。
6. **算清代价**：统计每日中断次数与每次浪费的加载时间，换算成“重做成本”；若重做成本接近折扣收益，竞价就不值得。

!!! warning "别把竞价当按需用"
    竞价节点被回收时，少则需要重新加载模型（示例 165 s 就绪），多则整段生成白做。把它放在在线基线里，等于把 SLO 押在概率上；而“设一个最高价保护自己”会让中断更频繁——文档原话是设了最高价的实例会比不设时更常被中断。

## 弹性的边界：冷启动是硬墙

{{fig:cloud-cost-elasticity|冷启动 6.4 分钟（示例 384s）时：突发 5 分钟等于全程冷启动、0 分钟可用；15 分钟只有 57% 有效；60 分钟才有 89% 有效。}}

上一页算过，示例里一次扩容的端到端就绪时间是 384 s（≈6.4 分钟）：节点供给 75 s、镜像 150 s、权重 64 s、初始化编译 95 s。把它和突发时长放在一起：

$$\eta_{\text{burst}} = \max\left(0,\, 1 - \frac{T_{\text{ready}}}{T_{\text{burst}}}\right)$$

- 突发 **5 分钟**：$\eta=0$。扩容还没就绪，突发已经结束，新增副本全程白开还占用节点。
- 突发 **15 分钟**：$\eta=57\%$。有效服务 8.6 分钟，勉强回本，前提是镜像与权重已经热在节点上。
- 突发 **60 分钟**：$\eta=89\%$。弹性划算，但要先确认云账号配额里还有可分配的 GPU（配额是硬上限，HPA 想扩 6 个但配额只给 4 张卡时，第 5 个副本永远 Pending）。

除冷启动之外，还有四条边界决定了弹性“能不能扩”：

1. **配额与容量供给**：账号/区域配额、实例类型在可用区的可售容量；实例紧缺时节点供给时间可能是分钟到小时量级（**量级估计**，随云与卡型变化），远慢于 Namespace 里的副本伸缩。
2. **缩容也要时间**：缩容走驱逐与优雅终止，最长请求未结束前 Pod 不退出；缩容太快会把在途流截断。
3. **状态不迁移**：缩容会丢掉副本内的 KV 与前缀缓存（前缀缓存见 [prefix caching]({{base}}/project/llm-inference/prefix-caching/)）；新副本从冷缓存开始，TTFT 会短暂变差。
4. **计费粒度**：缩到 0 之后，第一个请求要等完整冷启动；交互服务保留最少 1 个常驻副本更稳妥（理由与 vLLM 休眠模式的代价见 [服务化]({{base}}/project/llm-inference/serving/)）。

一个可执行的判定：若 **典型突发时长 < 2 × T_ready**，保留常驻副本（或热池），不要指望弹性；若 **P95 突发时长 > 4 × T_ready**，按排队长度/TTFT 扩缩划得来；介于两者之间，用最小副本 + 冷却时间（例如 10 分钟）+ 预热镜像与权重缓存的组合。扩缩信号用排队深度、P99 TTFT 而不是 GPU 利用率——具体指标定义见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 混部与错峰：把谷时的卡用起来

{{fig:cloud-cost-portfolio|一天 24 小时的 GPU 需求曲线（示例）：预留基线 40 卡覆盖谷值，按需补峰，谷段空出的卡跑竞价批处理。}}

- **错峰**：把可延迟的批任务（离线评测、数据合成、向量化）排到需求曲线的谷段，用队列与速率控制削峰。前提是批任务**有截止时间但允许延迟**、可重试、可切块。整点整点的同步（比如所有租户 9 点一起跑日报）会把谷段也填成峰，错峰要把租户的调度策略一起设计。
- **混部**：让不同负载共享同一张卡或节点。要分清三种做法与各自代价：
  1. **节点级混部（不同卡）**：节点上有的卡跑在线、有的卡跑离线；隔离相对好，但会共享 PCIe/NVLink 与宿主内存带宽，CPU/内存/磁盘 IO 要留余量。
  2. **GPU 级分区（MIG）**：每张卡切出独立切片，硬件级显存与故障隔离（NVIDIA 文档），适合小模型多租户；profile 限制了大模型的显存，切不动大模型。
  3. **时间片共享**：同一个 GPU 上多个 Pod 轮流用，NVIDIA 文档明确没有显存/故障隔离，且 DCGM-Exporter 无法把指标归到容器。**不要把有 SLO 的在线推理与批处理做时间片混部**：延迟互相拖，出问题还说不清是谁。
- **LLM 的特殊性**：在线 decode 是显存带宽与延迟敏感型，离线批量的长 prefill 会大量占用算力与带宽。Kubernetes 的 PriorityClass 能抢占整个 Pod，却管不住同一张卡上另一个进程的算术强度——混部前先压测，或者直接分区/分池（机制层面的判断；具体影响幅度要用你的压测测）。
- **归因与回款**：混部要能说清“谁用了多少”。按命名空间统计申请的 GPU 时数 × 运行小时，再和云账单对账；时间片下这种归因会失真，MIG 或独占池更可靠。

## 一个可以复算的成本算例

假设一个区域的服务一天 24 小时的 GPU 需求为下面这组示例值（均值约 60 卡、峰值 100 卡），预留基线取 40 卡，三类容量的示例单价为：预留 1.6、按需 2.4、竞价 0.9（USD/GPU·小时，**全部是示例量级**）。月小时数取 730，一个月折合 $730/24 \approx 30.42$ 天。三个分量的公式：

$$C_{\text{res}} = 730 \cdot N_{\text{base}} \cdot P_{\text{res}}$$

$$C_{\text{ond}} = \frac{730}{24} \sum_{h=1}^{24} \max(D_h - N_{\text{base}}, 0) \cdot P_{\text{ond}}$$

$$C_{\text{spot}} = \frac{730}{24} \sum_{h=1}^{24} \max(N_{\text{base}} - D_h, 0) \cdot P_{\text{spot}}$$

其中 $D_h$ 是第 $h$ 小时的 GPU 需求，$N_{\text{base}}$ 是预留卡数；按需补峰，谷段（需求低于基线）的余量拿去跑竞价批处理。完整复算：

```python
# 三层容量组合的月成本（全部为示例量级，不代表任何厂商报价）
hours = 730
reserved_gpu_h = 1.6      # 预留/承诺 GPU 小时单价（示例）
ondemand_gpu_h = 2.4      # 按需 GPU 小时单价（示例）
spot_gpu_h = 0.9          # 竞价 GPU 小时单价（示例；中断不赔付）
demand = [30,26,22,20,20,24,32,44,58,70,76,78,72,70,74,78,84,92,98,100,92,76,58,42]  # 24h 每小时 GPU 需求（示例）
base = 40                 # 预留基线卡数（覆盖谷值）
days = hours / 24
ond = [max(d, base) - base for d in demand]
spot_used = [base - d for d in demand if d < base]
reserved_hours = base * hours
ondemand_hours = sum(ond) * days
spot_hours = sum(spot_used) * days
cost_res = reserved_hours * reserved_gpu_h
cost_ond = ondemand_hours * ondemand_gpu_h
cost_spot = spot_hours * spot_gpu_h
cost_portfolio = cost_res + cost_ond + cost_spot
cost_always = sum(demand) * days * ondemand_gpu_h
cost_peak = max(demand) * hours * ondemand_gpu_h
print(f"月 GPU 时：预留 {reserved_hours:.0f}，按需补峰 {ondemand_hours:.0f}，谷段竞价 {spot_hours:.0f}")
print(f"全部按需(按实际需求) = ${cost_always:,.0f}/月")
print(f"按峰值常驻(100 卡)   = ${cost_peak:,.0f}/月")
print(f"三层组合            = ${cost_portfolio:,.0f}/月（预留 ${cost_res:,.0f} + 按需 ${cost_ond:,.0f} + 竞价 ${cost_spot:,.0f}）")
print(f"相对全按需节省 {(1-cost_portfolio/cost_always)*100:.1f}%，相对峰值常驻节省 {(1-cost_portfolio/cost_peak)*100:.1f}%")
total_gpu_h = reserved_hours + ondemand_hours + spot_hours
delivered_m = total_gpu_h * 3600 * 1500 / 1e6   # 假设每 GPU 小时交付 1500 tok/s
print(f"若每 GPU 小时交付 1500 tok/s：月交付 {delivered_m:,.0f} M token，单位成本 ${cost_portfolio/delivered_m:.3f}/M token")
cold = 384
for burst_min in (5, 15, 60):
    useful = max(0, burst_min * 60 - cold)
    print(f"突发 {burst_min:2d} 分钟：可服务 {useful/60:.1f} 分钟，占有效期待 {useful/(burst_min*60):.0%}")
```

```output
月 GPU 时：预留 29200，按需补峰 17702，谷段竞价 3224
全部按需(按实际需求) = $104,828/月
按峰值常驻(100 卡)   = $175,200/月
三层组合            = $92,108/月（预留 $46,720 + 按需 $42,486 + 竞价 $2,902）
相对全按需节省 12.1%，相对峰值常驻节省 47.4%
若每 GPU 小时交付 1500 tok/s：月交付 270,684 M token，单位成本 $0.340/M token
突发  5 分钟：可服务 0.0 分钟，占有效期待 0%
突发 15 分钟：可服务 8.6 分钟，占有效期待 57%
突发 60 分钟：可服务 53.6 分钟，占有效期待 89%
```

把结果整理成三栏对比（示例量级）：

| 策略 | 月成本（USD，示例） | 相对峰值常驻 | 主要代价 |
| --- | --- | --- | --- |
| 峰值常驻（100 卡全按需） | 175,200 | 100% | 谷段大量闲置 |
| 全按需（按实际需求） | 104,828 | 60% | 无预留折扣，峰值账单高 |
| 三层组合（预留 40 + 按需 + 竞价） | 92,108 | 53% | 需预测基线，竞价任务要能重试 |

读法（与代码输出一致）：

1. 组合相对峰值常驻省 **47.4%**，相对全按需省 **12.1%**；其中竞价只贡献 **2,902 美元**（谷段只有 3,224 GPU 时），**真正的大头是把基线从按需换成预留（70,080 美元 → 46,720 美元）以及削掉峰值闲置**。
2. 单月 92,108 USD 换来 29200 + 17702 + 3224 = 50,126 GPU 时；按示例的 1500 tok/s 每卡时，月交付约 270,684 M token，单位成本约 **$0.340 / M token**。换吞吐假设就把 1500 换掉，公式不变。
3. 弹性边界同样在代码里复算：冷启动 384 s 下，5 分钟突发可服务 0 分钟、15 分钟有效 8.6 分钟（57%）、60 分钟有效 53.6 分钟（89%）。
4. 若整段不用竞价，成本变成 92,108 + 3,224×(2.4−0.9) = 92,108 + 4,836 = 96,944 USD，相对峰值常驻仍省 44.7%——说明**先做基线与削峰，再谈竞价**的顺序是对的。

## 常见误区

1. **只看竞价折扣，不看中断成本**：替代副本就绪时间长于通知提前量，掉的是容量与 SLO，不只是多跑几分钟。
2. **用竞价跑在线基线**：基线是承诺，不该押在可回收容量上；竞价只加裕度。
3. **按平均需求预留**：均值会在谷段浪费时间，按峰值又等于全按需；基线取 P20–P30 分位附近更稳（示例里 40 卡约在谷值之上）。
4. **以为弹性对所有突发都有效**：突发短于冷启动时，新增副本还没就绪就结束了。
5. **忘了云账号配额是硬上限**：副本伸缩器成功，节点/GPU 却批不下来，Pod 一直 Pending。
6. **混部不做隔离**：在线 decode 与离线大批量共享一张卡，P99 ITL 被拖高，且时间片下指标归因不到容器。
7. **用 GPU 利用率做扩缩信号**：decode 为主时 GPU 利用率不高但队列已经堆了；用排队与 TTFT。
8. **把“按秒计费”当成随时开关零成本**：存储、镜像仓库、日志与冷启动都在花钱，计费粒度也各云不同（未逐家核实）。

## 下一步

成本压下来不等于能上线：上线前仍要按 [K8s 上的推理服务与 GPU 调度]({{base}}/project/inference-deployment/cloud-k8s/) 检查探针、隔离与冷启动预算，按 [服务化]({{base}}/project/llm-inference/serving/) 核对路由与 SLO 闸门，再用 [验收测试]({{base}}/project/inference-deployment/acceptance/) 的压测口径确认降本后的配置没有破延迟指标。定价与容量决策要回到自己的实测，压测方法见 [怎么测才可信]({{base}}/project/llm-inference/benchmarking/)。
