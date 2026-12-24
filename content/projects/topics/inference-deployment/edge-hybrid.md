---
title: 端云协同：什么时候本地算、什么时候上云
summary: 分工先过四个问题（合规、能力、网络、预算），按顺序短路而不是打分；离线靠健康检查与三级回退阶梯兜底，不能只看 navigator.onLine；成本要按「本命率 × 升级率」算云账单，再把包体、电量与发版算进端侧成本。给出一份可运行的判定函数与复算模型。
points:
  - 分工原则
  - 离线兜底
  - 成本与体验的平衡
src: "[MDN navigator.onLine](https://developer.mozilla.org/en-US/docs/Web/API/Navigator/onLine) · [Apple ProcessInfo.thermalState](https://developer.apple.com/documentation/foundation/processinfo/thermalstate) · [Android PowerManager 热状态](https://developer.android.com/reference/android/os/PowerManager#getCurrentThermalStatus()) · [llama-server 接口](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [vLLM 指标说明](https://docs.vllm.ai/)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14.6
see_also: [inference-deployment/edge-llamacpp, inference-deployment/edge-mobile, llm-inference/metrics, llm-inference/llama-server, llm-inference/decision-tree, inference-deployment/deploy-planning, inference-deployment/rollout]
tags: [端云协同, 路由, 回退, 离线, 成本, 熔断, 埋点]
---

## 场景：同一个助手，两种问题

用户问「我上周那张报销单的附件叫什么」——端上 2B 模型翻一下本地记录就能答，数据不用出手机。接着问「把这份 30 页合同总结成风险清单并给修改建议」——本地模型上下文不够、能力也不够，必须上云。

端云协同要回答四件事：**什么留在端、什么上云、断网了怎么办、这样做值不值**。这一页把这四件事做成可执行的判定清单：一个可运行的 `route()` 函数、一套回退阶梯、一个能复算的成本模型。前置页：[llama.cpp 端侧部署]({{base}}/project/inference-deployment/edge-llamacpp/)、[手机与浏览器上的推理]({{base}}/project/inference-deployment/edge-mobile/)。

## 一、分工原则：四个问题，按顺序短路

{{fig:edge-hybrid-decide|端云判定的四个问题。从上往下问，任何一问答完就分流；不是四项打分求和。先问合规再问能力，是为了不把不该出端的数据发出去。}}

四个问题的顺序是有讲究的：

1. **数据可以出端吗？** 合规与隐私是一票否决，排第一。企业文档、医疗记录、带 PII 的会话必须留在端上（或直接拒答）。这一问错了不可挽回，后面的优化都白做。
2. **超出本地模型能力吗？** 两个子条件：上下文长度超过本地的 `-c` 余量；任务类型超出小模型能力（多步工具调用、长文总结、代码）。
3. **网络通、延迟够吗？** 不通就回本地降级；通则要比较「上云首字」与「本地首字」。
4. **云端预算还有吗？** 预算用尽时回本地或排队，而不是静默失败。

### 为什么本地优先：延迟账

{{fig:edge-hybrid-ttft|三条路的首字时间（示例量级）。本地优先把 P50 压到 150 ms，代价是 P95 在走云端时多花 900 ms 的判定窗口。}}

数字是示例量级，但结构是真实的：

- **纯本地**：TTFT ≈ 150 ms（4B、4K 上下文、手机上已加载）；能力有限。
- **纯云端**：TTFT = RTT 80 + 预填充 300 + 排队 140 ≈ 520 ms；能力强。
- **本地优先 + 超时上云**：P50 走本地 150 ms；P95 = 900 ms 判定窗口 + 520 ms 云端 ≈ 1420 ms。

取舍很清楚：**如果你把判定窗口做成 300 ms，P95 降到 820 ms，但误判（本地已经答了一半又改口）会变多**。所以窗口大小要作为可调参数，用真实流量选：先按 600 ms 起步，看「升级率」与「重答率」再调。

## 二、判定清单：一个可运行的函数

下面是判定逻辑的最小实现。注意规则是**短路**的：硬规则（合规、上下文）在软信号（置信度、分类器）之前。

```python
def route(can_leave: bool, ctx_tokens: int, net_ok: bool, budget_left: float) -> tuple[str, str]:
    """端云判定：规则按顺序短路，返回 (路径, 理由)。阈值只是起点。"""
    if not can_leave:
        return "local", "数据不能出端"
    if ctx_tokens > 4096:
        return ("cloud", "超出本地上下文") if (net_ok and budget_left > 0) else ("local", "超长且云不可用：截断后本地答")
    if not net_ok:
        return "local", "网络不可用"
    if budget_left <= 0:
        return "local", "云预算用尽"
    return "local", "默认本地优先"


cases = [
    ("医疗记录(不能出端)", dict(can_leave=False, ctx_tokens=1200, net_ok=True, budget_left=5.0)),
    ("普通问答", dict(can_leave=True, ctx_tokens=900, net_ok=True, budget_left=5.0)),
    ("9000 token 文档", dict(can_leave=True, ctx_tokens=9000, net_ok=True, budget_left=5.0)),
    ("同上但断网", dict(can_leave=True, ctx_tokens=9000, net_ok=False, budget_left=5.0)),
    ("预算用完", dict(can_leave=True, ctx_tokens=900, net_ok=True, budget_left=0.0)),
]
for name, kw in cases:
    path, why = route(**kw)
    print(f"{name:16s} → {path:5s}（{why}）")
```

```output
医疗记录(不能出端)       → local（数据不能出端）
普通问答             → local（默认本地优先）
9000 token 文档    → cloud（超出本地上下文）
同上但断网            → local（超长且云不可用：截断后本地答）
预算用完             → local（云预算用尽）
```

把规则落成可运维的表（比代码更重要的是这张表能被日志验证）：

| 触发条件 | 判据 | 动作 | 埋点字段 |
| --- | --- | --- | --- |
| 合规 | 数据分级 / 字段命中 PII | 只本地，或拒答 | `route=local`, `reason=policy` |
| 上下文 | tokens > 本地 `-c` − 余量 | 上云；云不可用则截断 | `reason=ctx` |
| 断网 | 健康检查失败 | 本地 + 降级 | `reason=offline` |
| 低置信 | 置信度 < 阈值（离线评测选出） | 上云 | `reason=low_conf` |
| 预算 | 当日云 token 用尽 | 本地 / 排队 | `reason=budget` |

三个实现细节：

- **阈值从哪来**：上下文阈值不是拍脑袋，它来自本地 `-c` 减掉系统提示词与输出预留（见 [llama.cpp 端侧部署]({{base}}/project/inference-deployment/edge-llamacpp/) 的 KV 账）；置信度阈值用一批标注过的问题在本地模型上扫一遍，选「升级率 × 用户可接受度」的拐点。
- **每条决策都要有 reason**：`path` 与 `reason` 写进日志，后面才能算「命中率」「升级率」「每条路径的 P95」。指标口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。
- **不要两套 prompt**：本地与云端用同一份 system prompt 与同一个 chat 模板（llama-server 的 `--chat-template` 取自 GGUF 元数据，`--jinja` 默认开，`tools/server/README.md:246`），否则用户会感到「换个问题就换了个人格」。

## 三、离线兜底：三级阶梯 + 健康检查

{{fig:edge-hybrid-ladder|三级回退阶梯：本地小模型 → 云端大模型 → 静态兜底。每一级都写清触发条件，级数别超过 3，否则延迟不可控、埋点也难对齐。}}

### 在线检测：不要用 navigator.onLine 当判据

`navigator.onLine` 只反映网络接口状态：Wi-Fi 连着但出口断了它仍是 `true`；MDN 文档也说明各浏览器的实现并不一致（有的只判断能否连到局域网）。正确做法是**探测你自己的健康检查端点**：

- **本地**：llama-server 的 `GET /health`（默认监听 `127.0.0.1`，端口 `9931`，`common/common.h:675,701`）；
- **云端**：带 1–2 s 超时的轻量 `HEAD`/`health` 请求，失败计入熔断器。

熔断器最小实现（状态机）：连续 3 次失败 → 熔断 30 s → 到点放 1 个探测请求 → 成功则关闭、失败则再等 30 s（指数退避）。这些数字是常见做法，按你的超时预算调整。

```bash
# 检查点：本地与云端各自用一条命令验证健康检查，别在 App 里临时拼
curl -s -m 1 http://127.0.0.1:9931/health    # 本地 llama-server
curl -sI -m 1 http://127.0.0.1:9931/v1/models | head -1   # 有 200 就说明服务在
```

### 故障场景到动作的对照

| 场景 | 怎么检测 | 动作 | 用户看到 |
| --- | --- | --- | --- |
| 完全离线 | 本地 health 200、云端探测失败 | 全程本地，限制 `-c` | 顶部「离线模式」标记 |
| 云端超时 | 探测超时 / 熔断打开 | 本地 + 提示可能不准 | 「网络不稳，先用本地回答」 |
| 本地 OOM 退出 | 进程/上下文创建失败 | 云端优先 + 小一档模型 | 自动切换，不暴露细节 |
| 设备过热 | `thermalState` 到 serious/critical | 降线程 → 停本地 | 「设备较热，已切云端」 |
| 预算用尽 | 当日计数到阈值 | 本地 / 排队 | 「今日额度已用完」 |

### 降级时别让体验断崖

- **本地已有内容就先给**：本地的短答可以先显示，能上云再替换或补充（要标记「正在用更强的模型」）。
- **限制输入**：离线时把输入截断到本地 `-c` 的可用范围，并明确告诉用户截断了什么。
- **复用提示词缓存**：llama-server 的 `cache_prompt` 默认开启（`common/common.h:682`），离线多轮对话里不变的前缀不用重算，第一句之后会快很多。

## 四、成本与体验的平衡

{{fig:edge-hybrid-cost|以 1 万请求/天、2K 输入 + 300 输出为例：本地命中率从 0% 到 95%，月云账单从 435 美元降到 21.75 美元（未计升级的基准线）；蓝线再算 5% 本地没答好、升级到云端的请求，95% 命中率时是 42.41 美元。}}

复算模型（单价是示例量级，换成你的真实报价）：

$$
\text{月成本} = \text{请求数/天} \times 30 \times \text{单请求云端价} \times \left(1 - \text{命中率} + \text{命中率} \times \text{升级率}\right)
$$

其中单请求云端价 $= (\text{输入 token} \times P_{in} + \text{输出 token} \times P_{out}) / 10^6$。

```python
REQ_PER_DAY, DAYS = 10_000, 30
PROMPT_TOK, OUT_TOK = 2000, 300
P_IN, P_OUT = 0.5, 1.5        # 美元 / 百万 token，示例量级

per_req = (PROMPT_TOK * P_IN + OUT_TOK * P_OUT) / 1e6
full = per_req * REQ_PER_DAY * DAYS
print(f"每个云端请求 ${per_req:.5f}；全量上云 {REQ_PER_DAY} 请求/天 × {DAYS} 天 = ${full:,.2f}/月")
for hit in (0, 20, 40, 60, 80, 95):
    cloud_frac = (100 - hit) / 100 + hit / 100 * 0.05     # 5% 本地没答好，升级到云端
    print(f"本地命中 {hit:2d}%：云调用占比 {cloud_frac * 100:5.1f}% → ${full * cloud_frac:7.2f}/月")
```

```output
每个云端请求 $0.00145；全量上云 10000 请求/天 × 30 天 = $435.00/月
本地命中  0%：云调用占比 100.0% → $ 435.00/月
本地命中 20%：云调用占比  81.0% → $ 352.35/月
本地命中 40%：云调用占比  62.0% → $ 269.70/月
本地命中 60%：云调用占比  43.0% → $ 187.05/月
本地命中 80%：云调用占比  24.0% → $ 104.40/月
本地命中 95%：云调用占比   9.8% → $  42.41/月
```

这张表最容易被读错的一点：**命中率 80% 并不是「省下 80%」那么简单**——如果本地答不准，用户会重问，那 5% 的升级率会把曲线抬高一条（图里蓝线）。所以「本地能答多少」不等于「本地答对多少」，两个数要分别测。

### 端侧不是免费

云账单降下去的同时，端侧增加了这些成本：

- **包体 / 下载流量**：每个新设备第一次要下 1.4–4.6 GiB（2B/4B/8B Q4），按 CDN 流量计费，一次性但随用户数线性增长。
- **电量与发热**：端侧推理的电量开销随使用量增长；发热还会触发降频（见 [手机与浏览器]({{base}}/project/inference-deployment/edge-mobile/)）。
- **研发与机型矩阵**：至少要在你 TOP 的几类机型上测（低端机可能跑不动 4B）。
- **发版**：模型换了要随 App 发版；如果模型是下载的，还要有版本与回滚机制。

一个粗略的权衡：如果月省下的云账单 300 美元、用户 10 万，每设备首次下载 2 GiB、CDN 单价量级 0.05 美元/GB，首月流量成本就是 10,000 美元——**端侧的经济性取决于「同一台设备会问多少次」**。低频用户（装完只试一次）在云端更便宜；高频用户（每天几十次）端侧才省得回来。

### 体验的一致性

- 本地与云端的**延迟差**让用户会有「这次快那次慢」的感受：用 「正在用更强的模型」「已切换到本地」这类状态提示把差异讲清楚，比假装一致更好。
- 本地小模型的**答错风格**和云端不同：建议本地只在「规则明确、查询型」问题上直接作答；开放问题默认上云。
- **判定窗口是体验旋钮**：窗口短 → P95 低、误判多；窗口长 → 判定准、P95 高。先把两个数字（升级率、重答率）埋进日志，再定。

## 五、上线前怎么验证

1. **影子模式先跑一周**：只记录 `route` 决策与 `reason`，不真的切换；用日志估出「如果按这套规则跑，命中率是多少、云账单是多少」。
2. **同题对比**：抽 100–300 条真实问题，本地与云端各答一遍，人工或评分模型打分，定置信度阈值与「哪些问题必须上云」。
3. **按路径看指标**：P95 TTFT、错误率、升级率要按 `path` 分组；总体平均会把两条路的差异抹掉（口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。
4. **灰度与回滚**：先 5% 用户开端侧路由，观察失败率与投诉；回滚条件是「离线兜底触发率异常」或「本地重答率超过阈值」（流程见 [上线与回滚]({{base}}/project/inference-deployment/rollout/)）。
5. **端侧也要验收**：端上延迟、首次加载、发热节流都要进验收用例，见 [验收测试]({{base}}/project/inference-deployment/acceptance/)。

## 常见误区

1. **把本地当零成本。** 电量、包体下载、机型矩阵、发版都要算钱；低频用户反而更贵。
2. **只看平均值。** P50 好看没用，用户抱怨的是 P95——而 P95 往往就是「判定窗口 + 云端」那一段。
3. **用 `navigator.onLine` 当在线判据。** 它是弱信号，必须探测自己的健康检查端点。
4. **两套 prompt 或两个模型风格不一致。** 用户感知是「回答忽然变笨/变味」。
5. **不埋 `path` 与 `reason`。** 出问题无法归因，也无法评估规则改动的影响。
6. **用同一套阈值对所有设备。** 4 GiB 与 16 GiB 的设备，本地上下文与能装的模型完全不同，阈值应该按设备档位分组。

## 接下一页

端侧与端云协同讲完之后，部署的另外两条主线是 [云上托管]({{base}}/project/inference-deployment/cloud-managed/) 与 [K8s 上的 GPU 调度]({{base}}/project/inference-deployment/cloud-k8s/)：如果端侧算下来不划算，那就直接上云。
