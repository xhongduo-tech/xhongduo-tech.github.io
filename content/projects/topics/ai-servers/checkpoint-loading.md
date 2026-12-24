---
title: 权重加载路径与首字节延迟
summary: 权重加载是六步流水：解析、读分片、拷入显存、后处理、图捕获与编译、显存剖析；safetensors 与 GGUF 都靠 mmap 按偏移读张量，真正压冷启动要先量清每一步，而不是只优化读盘。
points:
  - 加载过程分哪几步
  - 内存映射与格式的影响
  - 冷启动时间怎么压
src: "[vLLM 加载器源码](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/model_loader) · [vLLM LoadConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/load.py) · [llama.cpp GGUF 解析](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp) · [llama.cpp 模型加载](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model-loader.cpp)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/edge-workstations, ai-servers/storage-io, llm-inference/vllm-arch, llm-inference/vllm-perf, ai-servers/pcie-cxl]
tags: [权重加载, safetensors, GGUF, mmap, 冷启动, TTFT]
---

## 140 GB 的权重，为什么启动要 30 秒

把 140 GB 的权重从 NVMe 读出来，按单盘 Gen5 的 14 GB/s 算只要 10 秒；按 8 盘阵列算只要 2 秒。可实际启动一个 70B 模型的推理引擎，常常是 30 秒到一分钟。**多出来的时间不在读盘，而在加载之后的几步**：逐张量拷进显存、权重后处理、编译与图捕获、显存剖析。这一页把整个过程拆开，再算一遍「首字节延迟」里每一项占多少。

{{fig:checkpoint-loading-stages|加载的六个阶段与各自的耗时量级：只有 ② 与 ③、③ 与 ④ 可以重叠，⑤ 与 ⑥ 要等权重全部就位。}}

## 六步：先看清每一步在做什么

以 vLLM 为例（仓库 main @ 2bf3418）：

1. **解析**：`DefaultModelLoader._prepare_weights` 决定文件列表。本地目录直接用；不是本地目录就走下载。`load_format` 决定匹配哪些文件：`hf` 匹配 `*.safetensors` 与 `*.bin`，`safetensors` 只匹配 `*.safetensors`，`mistral` 匹配 `consolidated*.safetensors`；有 index 文件时按权重表过滤分片。`vllm/model_executor/model_loader/__init__.py` 把 14 种 `load_format` 映射到 7 个 loader 类：`auto/hf/safetensors/fastsafetensors/instanttensor/mistral/npcache/pt` → `DefaultModelLoader`，`runai_streamer` → `RunaiModelStreamerLoader`，`sharded_state`/`runai_streamer_sharded` → `ShardedStateLoader`，`tensorizer` → `TensorizerLoader`，`ipc_cache` → `IpcWeightCacheLoader`，`model_share` → `ModelShareLoader`，`modelexpress` → `ModelExpressModelLoader`。
2. **读分片**：见上一页——lazy（mmap）/ eager / prefetch / 多线程 / 流式。
3. **拷入显存**：`BaseModelLoader.load_model`（`base_loader.py:131`）在目标设备上创建模型，记录「Initializing model took … seconds」，再调 `load_weights`（`default_loader.py:565`）。后者从 `get_all_weights` 逐张量迭代，用 `default_weight_loader` 把张量拷进参数。
4. **权重后处理**：量化、转置、融合——在 `load_weights` 的逐张量循环里顺手做完，所以能和拷卡重叠。
5. **图捕获与编译**：CUDA graph 捕获、`torch.compile`，量级是秒到几十秒。
6. **显存剖析与 KV 分配**：实测峰值内存，决定 KV cache 块数。

```python
model_gb, gpus = 140.0, 8
peak_pcie = 64.0      # GB/s，PCIe Gen5 x16 单向
t_read = model_gb / 14.0          # 单盘 Gen5 的 14 GB/s
t_read_raid = model_gb / 80.0     # 8 盘阵列约 80 GB/s
t_read_warm = model_gb / 100.0    # 页缓存命中的内存带宽量级
t_h2d = model_gb / (gpus * peak_pcie)  # 8 卡并行拷入的乐观下界
t_post, t_compile, t_profile = 2.0, 20.0, 3.0
print(f"读盘（单盘 14 GB/s）: {t_read:.1f} s")
print(f"读盘（8 盘 80 GB/s）: {t_read_raid:.1f} s")
print(f"读页缓存（100 GB/s 量级）: {t_read_warm:.1f} s")
print(f"H2D（8 卡并行，乐观下界）: {t_h2d:.2f} s")
print(f"后处理 {t_post} s + 编译/图捕获 {t_compile} s + 显存剖析 {t_profile} s")
for name, tr in (("冷启动（单盘）", t_read), ("冷启动（阵列）", t_read_raid), ("热启动（页缓存）", t_read_warm)):
    print(f"{name}: 合计约 {tr + t_post + t_compile + t_profile:.1f} s")
```

```output
读盘（单盘 14 GB/s）: 10.0 s
读盘（8 盘 80 GB/s）: 1.8 s
读页缓存（100 GB/s 量级）: 1.4 s
H2D（8 卡并行，乐观下界）: 0.27 s
后处理 2.0 s + 编译/图捕获 20.0 s + 显存剖析 3.0 s
冷启动（单盘）: 合计约 35.0 s
冷启动（阵列）: 合计约 26.8 s
热启动（页缓存）: 合计约 26.4 s
```

结果很清楚：读盘从 10 秒降到 1.4 秒，总时长只从 35 秒降到 26 秒——**编译与图捕获的 20 秒才是大头**（该数字为量级估计，随模型、精度与配置变化）。

## 格式与 mmap：safetensors 与 GGUF 都在做什么

{{fig:checkpoint-loading-formats|safetensors 与 GGUF 的文件布局：都把「元数据（小）」放在前面、张量数据放在后面并按偏移访问，所以都能 mmap。}}

**safetensors** 的布局是：文件头前 8 个字节是 JSON 头的长度，接着是 JSON 头（每个张量名 → dtype、shape、数据区偏移），后面是连续的数据区。于是读一个张量只要两步：读头（小），再按偏移读数据（大）。vLLM 的 lazy 策略用 `safe_open(st_file, framework="pt")` 打开文件、`get_tensor(name)` 逐张量取——底层就是按偏移读，而不是把整个文件读进内存。

**GGUF** 是 llama.cpp 的单文件格式。`ggml/src/gguf.cpp` 里的 `gguf_context` 保存版本、KV 元数据、张量信息表（含 `offset`，相对数据区起点）、`alignment`（默认 `GGUF_DEFAULT_ALIGNMENT`，32 字节）与 `data` 区在文件里的起始偏移。llama.cpp 的加载器（`src/llama-model-loader.cpp`）有几点值得记：

- `load_mode` 决定是否 mmap：`LLAMA_LOAD_MODE_AUTO`（默认，设备支持就 mmap）、`MMAP`、`MMAP_MLOCK`、`MLOCK`、`NONE`、`DIRECT_IO`；`--load-mode` 支持 `auto / none / mmap / mlock / mmap+mlock / dio`。
- mmap 的前提是对齐：`if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0)` 直接报错「cannot mmap」——因为 mmap 把张量指针直接放在文件偏移上。
- `init_mappings` 里 `prefetch_size = prefetch && use_mmap ? -1 : 0`，即开启预取时对映射区做整体预取（MAP_POPULATE 语义）。
- 不 mmap 时，张量要先读到临时缓冲区再拷进设备；`read_lazy`（按需从盘读 MoE 的行）反而**要求** mmap。

{{fig:checkpoint-loading-strategies|vLLM 的加载方式对照：读路径、主机内存代价与适用场景；前四种是 DefaultModelLoader 的 safetensors 策略，后几种是独立的 loader。}}

## 冷启动时间怎么压

把上面的分解变成可操作的三条：

1. **压 I/O 段（②）**：页缓存预热（prefetch）、预分片（sharded_state）、本地盘副本、对象存储流式读；决定的是 10 秒级还是 2 秒级。
2. **压拷贝与后处理（③④）**：多线程加载（`enable_multithread_load`）、逐张量流水线（后处理与 H2D 重叠）；决定的是几秒。
3. **压尾巴（⑤⑥）**：减少图捕获尺寸、复用已编译缓存、降低对编译的依赖；**这一段常常是最长的一段，也是最容易被忽略的一段。**

{{fig:checkpoint-loading-coldstart|三种启动方式的时间构成：冷启动、页缓存热的启动、常驻权重缓存；省下的读盘时间里，图捕获仍占 20 秒。}}

「首字节延迟」要分两种场景看：

- **常驻服务**：权重加载只发生在启动时，请求的首 token 延迟 = 排队 + 预填充（TTFT），与加载无关。这时优化加载是在减少发布/重启的停机时间。
- **按需拉起（serverless / 弹性）**：一次冷启动的全部时间都计入首个请求：

$$\text{首字节延迟}_{\text{冷}} \approx T_{\text{读取}} + T_{\text{后处理}} + T_{\text{编译}} + T_{\text{剖析}} + T_{\text{排队}} + T_{\text{预填充}}$$

所以 serverless 推理爱用「常驻池 + 提前预热」：把 T_读取 和 T_编译 从请求路径上拿掉，或者用 ipc_cache / model_share 映射现成的权重。

## llama.cpp 的一条加载路径（对照）

llama.cpp 的加载顺序与 vLLM 不同：先 `gguf_init_from_file` 解析头（只读元数据），再由 `load_mode` 决定是否 mmap；`init_mappings` 建立映射（可带预取）；然后按后端把张量分配到 CPU 或 GPU 的 buffer——CPU 张量直接从映射指针用，GPU 张量拷到设备。`--mlock` 把映射锁在内存；`--load-mode dio` 用直接 I/O，loader 里有按 `read_alignment` 对齐缓冲再拷贝的逻辑。

对 MoE 模型，它还有 `read_lazy`：只把被路由到的行从盘读进来。这是单机大模型（权重远大于内存）能跑起来的关键，也说明 mmap 不只是省一次拷贝，还能支持按需读。

## 把观测落到指标上

优化之前先量。vLLM 在加载阶段会打印「Initializing model took X seconds」，并可按 `use_tqdm_on_load` 显示分片进度；`safetensors_weights_iterator` 在启动时打印文件系统类型、模型大小与可用内存，prefetch 完成时会打印耗时。自己加观测时，建议至少分开记四段：读/映射、权重拷入与后处理、编译与图捕获、显存剖析。四段的量级占比随模型与机器变化很大，先量再改，比照搬别人的调参清单可靠。

## 两个练习：换精度、反复重启

把模型从 FP16 换成 FP8 重启，权重体积减半（140 GB → 70 GB）。按上面的分解，读盘从 10 秒变 5 秒，H2D 从 0.27 秒变 0.14 秒，后处理、编译与剖析基本不变——总时长只从 35 秒降到 30 秒。有人承诺「换 FP8 能让启动时间减半」，说的往往是读盘那一段，不是端到端。反过来，若引擎支持常驻权重缓存（ipc_cache）或复用编译产物，压掉的才是真正的大头。

选择顺序可以固定：先看权重放在哪（本地盘 / 并行文件系统 / 对象存储）决定读策略；再看是否预分片（TP/PP 大于 1 时 sharded_state 最省 I/O）；最后看是否要反复重启（ipc_cache / model_share）。注意不要同时开 prefetch 与 eager：两者都占大量主机内存，模型接近可用内存上限时有 OOM 风险——vLLM 在模型超过可用内存 90% 时会跳过自动 prefetch 并告警。

## 为什么优化的方向是「重叠」与「跳过」

对比 vLLM 与 llama.cpp 的实现，加载路径的改进都沿着同一条主线：把「读」与「用」重叠，把不必要的读跳过。vLLM 的多线程与 prefetch 是在读这一端做并行，`local_expert_ids` 与 `sharded_state` 是在跳过不必要的读，`ipc_cache` 与 `model_share` 把读换成映射或远端拷贝；llama.cpp 的 mmap 与 `read_lazy` 则在「不读」上做文章。理解这条主线，看任何引擎的加载日志都能判断它卡在哪一步。

## 常见误区

1. **把 mmap 当成「不占内存」**：mmap 的页仍然进页缓存，占用的是系统内存；模型大于可用内存时一样会抖动。
2. **在网络文件系统上也用 lazy**：vLLM 的 LoadConfig 文档明确建议网络文件系统用 `eager`（整份读进内存），避免随机读；同时 prefetch 在模型 ≤ 90% 可用内存时自动开启。
3. **只优化读盘**：读盘从 10 秒降到 1.4 秒，总时长可能只降 25%；先量出每一段再决定优化哪里。
4. **忽略页缓存释放**：加载完不释放，页缓存会长期占着与模型等大的主机内存（`release_weight_page_cache` 默认关闭，需要自己权衡）。

## 接下一页

权重加载是一次性的开销；KV cache 的搬运是每个请求都可能发生的开销。[KV cache 卸载走哪条路]({{base}}/project/ai-servers/kv-offload-path/) 讲主机内存、SSD 与远端存储三条路怎么选。

---

**来源与核对**：vLLM 行为来自仓库源码（`base_loader.py` 的 `load_model`、`default_loader.py` 的 `_prepare_weights` / `load_weights`、`weight_utils.py` 的 `safetensors_weights_iterator` / `default_weight_loader`、`model_loader/__init__.py` 的 load_format 映射、`config/load.py` 的 LoadConfig 文档），版本 vLLM main @ 2bf3418（2026-12-23）。GGUF 布局与 mmap 行为来自 llama.cpp 仓库 `ggml/src/gguf.cpp`、`src/llama-model-loader.cpp` 与 `common/arg.cpp`（main @ 962e7fd，2026-12-24）。文中 20 秒的编译/图捕获与 2 秒后处理为量级估计，不是实测值。
