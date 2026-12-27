---
title: 上线与回滚
summary: 上线是把变更固化成可回滚的版本 ID，再用影子流量验质量、用灰度阶梯验线上差分、用可判定的条件回滚。这一页给出每一步的命令、检查点、放量窗口的样本量算法与变更记录模板；窗口与阈值均为示例量级，按你的 SLO 与流量定。
points:
  - 灰度与影子流量
  - 回滚条件
  - 变更记录
src: "[vLLM 在线服务文档](https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/README.md) · [sleep 模式文档](https://github.com/vllm-project/vllm/blob/main/docs/features/sleep_mode.md) · [vLLM bench serve 源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [Kubernetes Deployment 回滚](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#rolling-back-a-deployment) · [Nginx ngx_http_mirror_module](https://nginx.org/en/docs/http/ngx_http_mirror_module.html)"
verified: 2026-12-24
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [ai-servers/failure-domain, ai-servers/monitoring, inference-deployment/acceptance, inference-deployment/case-studies, inference-deployment/nvidia-production, llm-inference/benchmarking, llm-inference/metrics, inference-deployment/cloud-managed]
tags: [上线, 灰度, 影子流量, 回滚, 变更记录, 版本]
---

## 验收过了，然后呢

上一页 [验收测试]({{base}}/project/inference-deployment/acceptance/) 的结论是「这个配置在这个口径下达标」。上线要回答的是另外三个问题：**放多少流量、盯哪些数、什么条件下退回来**。

最容易出的差错不是模型不行，而是**没法退**：镜像用的是 tag（早被覆盖了）、启动参数只存在于某个人的 shell 历史里、压测用的 SLO 没记下来。出事时每个决定都要现查，回滚从两分钟变成一个下午。

所以顺序是：先把变更固化成**版本 ID**，再用**影子流量**验质量，再用**灰度阶梯**验线上差分，最后把**回滚条件与变更记录**写成能照着执行的东西。

## 让回滚有一个对象：把变更固化成版本

### 一个版本 = 四样东西

| 组成 | 记什么 | 为什么不能用别的代替 |
| --- | --- | --- |
| 镜像 | digest（`repo@sha256:...`） | tag 会被覆盖，第二天拉到的可能不是同一份镜像 |
| 权重 | safetensors 的 sha256，量化前后各记一次 | 「同一个模型」在量化档不同时是两份权重 |
| 启动参数 | 整条命令，或启动脚本的内容哈希 | 参数不同 = 不同版本，哪怕镜像与权重一样 |
| SLO 与口径 | 阈值、数据集、长度分布、到达率 | 数字不带口径就无法比较，也就无法回滚判断 |

{{fig:rollout-versions|变更四元组合成一个版本 ID；发布、灰度、回滚都只引用这个 ID。两个版本只差一个参数，也必须有不同 ID。}}

四元组可以直接哈希成一个短 ID，写进镜像标签、部署注解与变更记录：

```python
import hashlib


def version_id(image_digest: str, weights_sha256: str, args: str, sla: str) -> str:
    """四元组 → 12 位版本 ID；任何一项变了，ID 就变。"""
    h = hashlib.sha256()
    for part in (image_digest, weights_sha256, args, sla):
        h.update(part.strip().encode())
        h.update(b"\n")
    return h.hexdigest()[:12]


base = version_id("registry/vllm-chat@sha256:aaa111", "9f2c7d10", "serve.sh@v3", "slo-chat.yaml@v2")
only_args = version_id("registry/vllm-chat@sha256:aaa111", "9f2c7d10", "serve.sh@v4", "slo-chat.yaml@v2")
only_img = version_id("registry/vllm-chat@sha256:bbb222", "9f2c7d10", "serve.sh@v3", "slo-chat.yaml@v2")
print("基线：", base)
print("只改启动参数：", only_args, "同一版本？", base == only_args)
print("只换镜像：", only_img, "同一版本？", base == only_img)
```

```output
基线： e86bbaf4dae2
只改启动参数： 2c5234da5d60 同一版本？ False
只换镜像： ea8b710f6a59 同一版本？ False
```

### 版本标识要贴在三个地方

1. **部署注解**：`spec.template.metadata.annotations.version-id` 随 Pod 模板保存。仅写在 Deployment 顶层不足以标识实际运行的副本；
2. **响应头**：网关给每个响应加一个版本头（或者只在内部探针响应里加），灰度时才能按版本分组看指标；
3. **变更记录**：见本页最后一节。

!!! warning "用 tag 当版本是最常见的坑"
    `registry/vllm-chat:latest` 或 `:2026-12-24` 都是可变的。同一台机器明天 `pull` 到的东西可能完全不同。镜像可以用 tag 命名，但**回滚与审计要用 digest**；Kubernetes 里 `imagePullPolicy: Always` 与可变 tag 组合起来尤其危险：重启一次就可能换了代码。

## 影子流量：先验质量，不碰用户

### 它解决什么、代价是什么

影子流量（shadow / mirror traffic）把**真实的线上请求复制一份**给候选副本，候选的返回被丢弃，用户只看到基线的返回。它不需要用户分流、不需要改客户端，就能用真实输入分布验质量。

代价有三条，缺一条就会出事：

1. **容量**：候选要能扛住同样的 QPS。影子比例用 1%–10%，别一上来就 100%——那等于让候选承担全部流量却又不承担责任。
2. **共享资源**：候选必须跑在**独立副本**上。和基线共享卡的话，候选会把真实用户的尾延迟拖慢，而这次改动还没验完就已经影响线上。
3. **只能验质量，不能验尾延迟**：影子不背真实用户，压不出真实背压；它的延迟数字没有意义（除非单独做容量测试）。尾延迟要靠灰度阶段验。

{{fig:rollout-shadow|影子流量路径：入口把请求复制一份给候选，候选返回被丢弃；对比器只负责差异率、延迟与错误。三个检查点分别对齐流量、隔离资源、固定对比口径。}}

### 一条可执行的影子链路

网关层做镜像最省事。Nginx 的 mirror 模块（示例，按你的网关语法改；Envoy / Istio 有等价的 mirror 配置）：

```nginx
location /v1/chat/completions {
    mirror /shadow;
    mirror_request_body on;
    proxy_pass http://baseline_pool;
}

location = /shadow {
    internal;
    proxy_pass http://candidate_pool;
    proxy_read_timeout 60s;
}
```

候选池单独起一组副本，模型与参数就是本次要上线的那个版本：

```bash
# 候选副本：单独一组，端口与基线错开，模型名保持一致以便对比
vllm serve /models/chat-8b \
  --served-model-name chat --port 8001 \
  --max-model-len 16384 --max-num-seqs 512 \
  --kv-cache-dtype fp8 \
  --enable-sleep-mode
```

!!! warning "影子不要复制有副作用的请求"
    只镜像只读路径。下单、扣费、写库、发消息这类请求一旦被复制就是双份副作用。常见做法是在网关按路径与请求体字段白名单过滤，把「会改变状态」的请求排除在 mirror 之外。

### 影子阶段的三个检查点

1. **流量对齐**：候选的 QPS ≈ 线上 QPS × 镜像比例。如果差得远，说明 mirror 被限流或超时丢包，比的是两份不同的流量。
2. **资源隔离**：看基线的 P99 有没有被拉高。拉高了说明候选在抢资源，先把候选挪到独立卡或低峰再验。
3. **对比口径固定**：同 prompt、同 seed、贪心解码；记两个数——差异率与首个分歧位置（口径与 [验收测试]({{base}}/project/inference-deployment/acceptance/) 路径一一致）。差异率不高于「上一版之间的差 + 噪声带」才算通过。

## 灰度：按比例放量，看线上差分

### 放量阶梯

{{fig:rollout-canary|灰度五档 1% → 5% → 25% → 50% → 100%，每档一个观察窗口；放行只看三个数：错误率、P99 延迟、业务回退信号。}}

窗口长度不是拍脑袋定的：**它由「你能在多短时间内看清一个差异」决定**。最敏感的指标是错误率——下面把它算清楚。

### 一个窗口该有多长：错误率的样本量

假设基线错误率 0.1%，候选涨到 0.5%，你想在 95% 置信度、80% 功效下把这两个比例分开，每组需要多少条请求？

```python
import math
from statistics import NormalDist


def n_per_group(p1: float, p2: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """两样本比例检验的每组样本量（近似式，够用来定窗口）。"""
    nd = NormalDist()
    z_a, z_b = nd.inv_cdf(1 - alpha / 2), nd.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = (z_a * math.sqrt(2 * pbar * (1 - pbar))
           + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


qps, share = 20, 0.05
n = n_per_group(0.001, 0.005)
cand_qps = qps * share
print(f"每组需要的请求数：{n}")
print(f"候选侧 QPS = {cand_qps:.1f} → 至少 {n / cand_qps / 60:.0f} 分钟才看得清")
print(f"若只看 10 分钟（{int(cand_qps * 600)} 条候选请求），预期只多出约 {int(0.001 * cand_qps * 600)} 条错误")
```

```output
每组需要的请求数：2934
候选侧 QPS = 1.0 → 至少 49 分钟才看得清
若只看 10 分钟（600 条候选请求），预期只多出约 0 条错误
```

读法：小流量档位下，**错误率的差异要几十分钟才看得清**，而你直觉里通常只想看五分钟。这也解释了为什么低档位不能只盯错误率——错误率没变化，也可能是还没攒够样本。低档位先看均值与中位数延迟、看硬故障（OOM、重启、5xx 突发），档位上去、候选侧样本多了再看 P99 与错误率差分。

### 按什么分流：粒度决定结论

| 分流单位 | 适用 | 注意 |
| --- | --- | --- |
| 按请求随机 | 单轮、无状态、请求相互独立 | 同一会话前后可能落在不同版本 |
| 按会话 / 用户哈希 | 多轮对话 | 必须粘性：哈希到同一版本，否则用户在两版之间来回跳 |
| 按租户 / API key | B2B、有 SLA 的客户 | 先在小客户上放量，别拿大客户试 |
| 按区域 / 集群 | 多区域部署 | 不同区域流量分布不同，结论不能互搬 |

### 灰度看什么：差分，不是绝对值

绝对 SLO 在灰度里往往是误导：小流量下 P99 没有统计意义，而线上流量分布又和压测流量不一样（用户会贴长文本、会重试、会并发）。灰度阶段真正要看的是**同时刻的版本差分**：

- **错误**：按版本分组的 5xx、超时、连接重置、503（`--max-num-queued-reqs` 触顶也会产生 503）。
- **延迟**：P50 / P95 / P99 TTFT 与 ITL，按版本分组。
- **资源**：`vllm:num_preemptions`、显存水位、进程重启次数、GPU 利用率。
- **业务**：重试率、续写率、放弃率、平均输出长度。
- **质量**：持续抽样对比（与影子阶段同一口径）。

!!! hint "为什么用差分而不是绝对阈值"
    峰值时段线性的基线可能本来就破 SLO。灰度期间要问的是「候选比同一分钟的基线差多少」，不是「候选有没有达标」。差分受控，绝对值不受控。

### 检查点与命令

```bash
# 1) 部署与版本标签（Pod 带 version 标签，才能按版本分组看指标）
kubectl get pods -l app=vllm-chat -L version

# 2) 就绪状态：候选每个副本都 ready 才放量
kubectl rollout status deployment/vllm-chat-candidate

# 3) 切流：把 5% 的请求导向候选（权重文件 apply，示例）
kubectl apply -f canary-5.yaml

# 4) 看候选的就绪探针（注意用 /health_generate，不是 /health）
curl -s -o /dev/null -w '%{http_code}\n' http://candidate:8001/health_generate
```

!!! warning "就绪探针用 /health，会把不能服务的实例留在池子里"
    `/health` 只说明 API server 与 engine 进程活着；`/health_generate` 还会让每个 engine rank 真的跑一次模型，返回 503 时说明现在不能接生成请求。文档明确建议：`/health_generate` 用于 readiness，`/health` 用于 liveness（`docs/serving/online_serving/README.md:117`）。睡眠或排空中的实例 `/health` 仍返回 200（同文档 203 行），用错探针就会把流量送进去。

Kubernetes 侧的写法（示例）：

```yaml
readinessProbe:
  httpGet: { path: /health_generate, port: 8000 }
  periodSeconds: 10
  timeoutSeconds: 10
  failureThreshold: 3
livenessProbe:
  httpGet: { path: /health, port: 8000 }
  periodSeconds: 30
  failureThreshold: 6
```

### 灰度期间不要再调参数

灰度验的是「这个版本在线上是否成立」。灰度期间又改 `--max-num-seqs` 或批预算，差分就归因不清：坏了不知道是版本还是参数。要调参就退回验收阶段重跑一轮，出一个新版本 ID。

## 回滚条件：写成可判定的一行

{{fig:rollout-rollback|回滚触发的四类信号：错误率、延迟、健康、质量；前两类与健康类可自动执行，质量类需要当班决策。}}

| 信号 | 触发（阈值按你的 SLO 定，下面是写法） | 谁执行 |
| --- | --- | --- |
| 错误率 | 5xx 与超时占比 > 基线 + 1 个百分点，持续 5 min | 自动：网关按版本摘流 |
| 延迟 | P99 TTFT 或 ITL > SLO 的 2 倍，持续 5 min | 自动：回滚到上一版本 ID |
| 健康 | `/health_generate` 连续 503，或进程 OOM 重启 | 自动：摘流重启，不自动换版本 |
| 质量 | 抽样对比分歧率上升，或人工抽检发现退化 | 手动：当班决定，走同一版本 ID 回滚 |

三条纪律：

1. **「持续 5 min」必须写进去**。单点抖动会触发大量误回滚，灰度就变成了随机启停。
2. **延迟类用 SLO 的倍数，不用绝对值**。2 倍是个常见量级（示例），含义是「用户已经能感觉到」；按你的业务定。
3. **自动与手动分开**。错误率、延迟、健康这三类信号客观，适合自动；质量类信号带判断，交给人。

### 回滚不是只有一种动作

按严重程度分三级，先做最轻的：

1. **暂停放量并撤回候选流量**：把候选权重降回 0，流量 100% 回基线。确认基线有足够容量，再验证流量切换已经生效。适合「不确定是不是候选的问题」。
2. **回滚到上一版本 ID**：编排层回退（Kubernetes 的 `rollout undo`，或把部署里的 manifest 换回旧版本）。适合「确认是这次变更引起的」。
3. **摘流并重启**：进程级故障（OOM、CUDA 错误、死锁）。先摘流再重启，别让带病实例继续接流量。

### 回滚前先摘流：排空在跑的请求

`vllm serve --enable-sleep-mode` 之后，可以用 checkpoint 接口先排空引擎（`docs/serving/online_serving/README.md:203-207`）：

```bash
# 1) 摘流：把就绪探针判失败（K8s 侧删 Pod 或改 readiness），或者直接把权重降到 0
# 2) 排空：?mode=wait（默认）/ abort / keep 三种模式
curl -s -X POST 'http://candidate:8001/checkpoint/prepare?mode=wait'
# 3) 等它进入 prepared（200 表示已准备好，503 表示还没好，500 表示失败）
curl -s -o /dev/null -w '%{http_code}\n' http://candidate:8001/checkpoint/status
# 4) 恢复服务
curl -s -X POST 'http://candidate:8001/checkpoint/restore'
```

sleep 模式另外提供 `/sleep`、`/wake_up`、`/is_sleeping`（同文档 249-251 行）。注意文档里那句很关键：准备期间新请求拿到的错误是**可重试**的，而 `/health` 依然返回 200——这就是前面说的「就绪探针必须用 `/health_generate`」的原因。

### 回滚命令与验证

```bash
# 回到上一版本
kubectl rollout history deployment/vllm-chat
kubectl rollout undo deployment/vllm-chat
kubectl rollout status deployment/vllm-chat

# 验证：镜像 digest 与版本 ID 都回到旧值，而不是只看「重启成功」
kubectl get deployment vllm-chat -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
kubectl get deployment vllm-chat -o jsonpath='{.spec.template.metadata.annotations.version-id}{"\n"}'
```

!!! warning "回滚后要把三件事做完"
    1）**冻结**：下一次上线先停下来，把根因写清楚再动，否则同一个坑踩第二次；2）**留证**：日志、指标、影子对比、逐请求对比一起归档；3）**写记录**：回滚本身也是一次变更，要有版本 ID、原因与恢复时间。

## 变更记录：一屏之内回答三个问题

改了什么、凭什么、怎么退——评审只看这三行，其余是证据。

{{fig:rollout-record|变更记录的字段与示例：version / change / why / evidence / slo / before-after / rollback / owner。回滚命令写在同一行，出事不用现查。}}

模板（示例，复制到你的变更库里改）：

```yaml
version:  v2026-12-24-a            # 示例发布名，映射至不可变版本与 Pod 模板
change:   kv cache fp8 + max_num_seqs 1024 -> 512
why:      长 prompt 混跑时 ITL 的 P99 破线
evidence: acceptance-2026-12-24.json   # 命令、参数、seed、输出都在里面
slo:      {ttft_ms: 800, tpot_ms: 30, itl_ms: 40}
before:   goodput 18.2  p99_itl 46 ms  preempt 0
after:    goodput 21.0  p99_itl 27 ms  preempt 0
canary:   1% 30min / 5% 30min / 25% 1h / 50% 2h / 100%
rollback: kubectl rollout undo deployment/vllm-chat --to-revision=12
target_version: v2026-12-20-c
owner:    "@alice"
approved: "@bob"
```

这里的 12 是教学假设。用 `kubectl rollout history deployment/vllm-chat --revision=12` 核对目标 Pod 模板与发布记录，再确认环境、命名空间和操作权限。[回滚命令](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_rollout/kubectl_rollout_undo/)接收数字修订号，发布系统里的业务版本名不能直接传给它。

**一次看起来成功的回滚**。假设修订 12 和 13 都挂载同一个路径 `/models/current`，发布时覆盖了该目录的权重。退回 12 可以恢复旧参数，却仍可能加载新权重，因为 [Deployment 回滚只恢复 Pod 模板](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#rolling-back-a-deployment)。演练时复核容器内生效的权重清单、分词器和模板版本，再用固定请求比较行为。若权重采用不可变路径并保留旧版本，回退才有明确的目标。

字段的取舍规则：

- **`before` / `after` 必须是同一口径**。不同口径的数字放在一起比，比不写更糟。
- **`evidence` 指向验收记录**，而验收记录里必须有完整命令（见 [验收测试]({{base}}/project/inference-deployment/acceptance/) 的归档要求）。指向一次「口头压测」的变更记录等于没有证据。
- **`rollback` 写成能粘贴执行的命令**，不是「回滚到上一版」这种描述。
- **`canary` 记下实际走过的档位与窗口**，这是下次设窗口的依据。

变更记录的粒度：一个版本 ID 一条。同一版本有多次放量/回滚，追加在 `timeline` 里，不要新建条目——否则版本与事件变成多对一，查起来对不上。

## 常见误区

1. **用 tag 当版本**。镜像 `:latest` 随时可能变，回滚时拉到的不是旧版本。
2. **影子和基线共用卡**。影子把真实流量拖慢，还没上线就影响了用户。
3. **影子复制了有副作用的请求**。双份下单、双份扣费，事故等级立刻升级。
4. **按请求随机分流却不粘会话**。多轮对话在两版之间跳，用户体感是「时好时坏」。
5. **小流量档位看 P99**。几百条请求算不出 P99，更算不出错误率的差分。
6. **灰度期间又调参数**。差分归因不清，等于同时在验两件事。
7. **回滚没摘流**。带病实例继续接流量，回滚也来不及。
8. **readiness 用 `/health`**。睡眠/排空中的实例仍是 200，流量照样送进去。
9. **回滚后不冻结、不写记录**。同一个坑踩第二次，而且第二次没人记得第一次是怎么修的。
10. **窗口拍脑袋定**。错误率差分要几十分钟才看得清，五分钱五分钟的窗口只是在骗自己。

## 下一步

把这一页的流程套到四个具体场景里，看参数、算例与验收口径怎么落——见 [案例：几个典型场景的完整部署]({{base}}/project/inference-deployment/case-studies/)。生产侧的镜像分层、健康检查与滚动升级细节见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)；指标口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)；监控与告警的落地见 [监控]({{base}}/project/ai-servers/monitoring/)；失败域与冗余设计见 [失败域]({{base}}/project/ai-servers/failure-domain/)。
