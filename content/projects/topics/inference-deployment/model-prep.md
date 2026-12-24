---
title: 模型准备：权重、量化、分词器与许可证
summary: 权重要校验、模板要对齐、量化要先有基线、许可证要看清；这四件事任何一件出错，都会在上线后才暴露。
points:
  - 权重来源与校验
  - 什么时候先量化
  - 分词器与模板必须一致
  - 许可证与合规
src: "[Hugging Face 模型格式](https://huggingface.co/docs/safetensors) · [safetensors 格式规范](https://github.com/huggingface/safetensors#format) · [huggingface_hub HfApi](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api) · [vLLM 量化文档](https://docs.vllm.ai/) · [vLLM 源码](https://github.com/vllm-project/vllm)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [inference-deployment/env-basics, llm-inference/memory-ledger, llm-inference/quantization, llm-inference/quantization-families, inference-deployment/nvidia-single, inference-deployment/ascend-migration]
tags: [模型, 权重, 量化, 分词器, 许可证]
---

## 一条流水线，五个检查点

{{fig:model-prep-pipeline|模型准备的五步：来源、校验、量化、分词器与模板、许可证；第 ④ 步错了不报错，第 ⑤ 步错了上线后才暴露。}}

## 权重来源与校验

- **优先 safetensors。** 它只存张量数据，不含可执行代码；`.bin`（pickle）反序列化时可能执行任意代码。
- **核对哈希与文件完整性。** 分片模型要确认索引文件里的每个分片都在、大小对得上。
- **`--trust-remote-code` 要慎用。** 它允许执行模型仓库里的自定义代码，只对可信来源开启，并且要记录在案。

### 四道闸门：校验到什么程度

{{fig:model-prep-verify|四道闸门抓四种坏法：文件缺、大小短、内容被换、结构坏；都只读头部或流式哈希，不用把权重读进内存。}}

**① 文件都在。** 分片模型带一个 `model.safetensors.index.json`，`weight_map` 把张量名指到分片文件；把被引用的文件名去重，逐个查盘上是否存在：

```bash
python - <<'PY'
import json
from pathlib import Path

d = Path("/models/qwen3-8b")
idx = json.loads((d / "model.safetensors.index.json").read_text())
need = sorted(set(idx["weight_map"].values()))
print(len(need), "个分片，缺：", [f for f in need if not (d / f).exists()])
PY
```

单分片模型没有 index 文件，跳过这一步；文件名以你下载的那份为准（**先在你的环境验证**，有的仓库叫 `pytorch_model.safetensors.index.json`）。

**② 大小与 ③ 哈希对得上。** `HfApi().model_info(repo_id, files_metadata=True)` 为每个文件返回 `size` 与 LFS 的 `sha256`（`lfs.sha256`，见 [hf_api 文档](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api)）。拿它跟本地比：

```bash
python - <<'PY'
from huggingface_hub import HfApi

for s in HfApi().model_info("Qwen/Qwen3-8B", files_metadata=True).siblings:
    if s.rfilename.endswith(".safetensors"):
        print(s.size, s.lfs.sha256 if s.lfs else "非 LFS", s.rfilename)
PY
sha256sum /models/qwen3-8b/model-00001-of-00002.safetensors   # macOS 用 shasum -a 256
```

大小对不上多半是下载中断，哈希对不上是文件被换或下到了别的版本——都不该启动。哈希要读完整个文件（8B fp16 约 16 GB，即 14.9 GiB），**建议**下完算一次写进模型清单，平时启动只做 ① ② ④。

**④ 头部自洽。** safetensors 的布局只有三段：前 8 字节是小端无符号 64 位整数 `N`（JSON 头的字节数）→ `N` 字节 UTF-8 JSON 头 → 数据区。头里每个张量给 `dtype`、`shape`、`data_offsets`（`[BEGIN, END]`，相对数据区起点，`END - BEGIN` 就是张量字节数），`__metadata__` 放字符串元数据，数据区必须被完整覆盖、不能有空洞（[safetensors 格式规范](https://github.com/huggingface/safetensors#format) 的原文口径）。只读头部就能把这些查一遍：

```python
import hashlib
import json
import struct
import tempfile
from pathlib import Path

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1,
               "F8_E4M3": 1, "F8_E5M2": 1}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]        # 8 字节小端：JSON 头长度
        return json.loads(f.read(n).decode("utf-8")), 8 + n


def check_shard(path):
    """只读头部：跨度等于 dtype×shape，按 begin 排序后首尾相接、刚好覆盖数据区。"""
    header, head = read_header(path)
    size = Path(path).stat().st_size
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    covered, problems, spans = 0, [], []
    for name, meta in tensors.items():
        begin, end = meta["data_offsets"]
        nbytes = DTYPE_BYTES.get(meta["dtype"], 0)
        for d in meta["shape"]:
            nbytes *= d
        if end - begin != nbytes:
            problems.append(f"{name}: {end - begin} != {nbytes}")
        spans.append((begin, end, name))
        covered = max(covered, end)
    if head + covered != size:
        problems.append(f"头部 {head} + 数据区 {covered} != 文件 {size} 字节")
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            problems.append(f"{name}: 从 {begin} 开始，上一段结束在 {cursor}（空洞或重叠）")
        cursor = end
    return len(tensors), head, covered, problems


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


tmp = Path(tempfile.mkdtemp()) / "demo.safetensors"
hdr = {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
       "b": {"dtype": "F16", "shape": [4], "data_offsets": [16, 24]},
       "__metadata__": {"format": "pt"}}
blob = json.dumps(hdr).encode("utf-8")
tmp.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * 24)

n, head, covered, probs = check_shard(tmp)
print(f"正常：{n} 个张量，头部 {head} 字节，数据区 {covered} 字节，问题：{probs or '无'}")
print("sha256 前 16 位：", sha256_file(tmp)[:16])
tmp.write_bytes(tmp.read_bytes()[:-4])               # 模拟下载中断
print("截断后：", check_shard(tmp)[3])
```

```output
正常：2 个张量，头部 170 字节，数据区 24 字节，问题：无
sha256 前 16 位： af4533f873bb99e5
截断后： ['头部 170 + 数据区 24 != 文件 190 字节']
```

把 `demo.safetensors` 换成你的分片路径即可（纯标准库）；只读头部，毫秒级。

### 目录里还要有哪些文件

除权重外，目录里还得有 `config.json`（结构、`dtype`、`quantization_config`）、`tokenizer.json` 与 `tokenizer_config.json`（分词与模板）、`generation_config.json`（生成默认值）、`LICENSE`——缺 `config.json` 起不来，缺 tokenizer 那两个会静默掉质量，缺 `generation_config.json` 会改掉生成长度默认值。

vLLM 的 `load_format` 默认 `auto`：先按 safetensors 加载，找不到才退回 pytorch bin（`vllm/config/load.py:29`），所以目录里同时有 `.bin` 与 `.safetensors` 时不会碰 pickle。`--trust-remote-code` 默认 `False`（`vllm/config/model.py:232`）；要开它的模型在 `config.json` 里有 `auto_map`，`grep -n auto_map config.json` 可见——开了就会执行仓库里的 Python，来源与提交要记进清单。

## 分词器与模板必须一致

这是最隐蔽的一类问题：模板错了**不会报错**，只会让模型变笨。

- `tokenizer_config.json` 里的 `chat_template` 必须与训练时一致；
- 工具调用、多模态的模板片段也要一起核对；
- 升级框架或模型版本时，模板可能跟着变，回归测试必须覆盖。

判断方法很朴素：用同一段对话分别走「官方接口」和「你的服务」，比较 token 数与输出是否一致。

### 怎么查：三条可执行的检查

{{fig:model-prep-template|模板有三个来源（模型自带、服务端覆盖、请求自带），默认只认前两个；检查的终点是两边渲染出的 token id 序列是否相同。}}

**检查一：看文件。** 模板在 `tokenizer_config.json` 的 `chat_template` 里（字符串，或多个命名模板的列表）；同时看特殊 token 是否齐全——缺了只能从 `tokenizer.json` 推，服务端与训练时的行为可能不同：

```python
import hashlib


def fingerprint(tpl):
    """抹平换行与行尾空白后取指纹：同一模板在两台机器上应得到同一个值。"""
    norm = "\n".join(line.rstrip() for line in tpl.replace("\r\n", "\n").split("\n")).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def check_config(cfg):
    issues = []
    tpl = cfg.get("chat_template")
    if isinstance(tpl, list):              # 多个命名模板：请求不指定时用第一个
        tpl = tpl[0].get("template") if isinstance(tpl[0], dict) else tpl[0]
    if not tpl:
        issues.append("没有 chat_template：只能靠 --chat-template 或默认模板")
    else:
        if "add_generation_prompt" not in tpl:
            issues.append("模板不认 add_generation_prompt：起手可能缺助手前缀")
        if "tools" not in tpl:
            issues.append("模板不处理 tools：工具调用会退化成纯文本")
    issues += [f"缺 {k}" for k in ("bos_token", "eos_token", "pad_token") if k not in cfg]
    return tpl, issues


good = {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>",
        "chat_template": "{% if tools %}<tools>{% endif %}\n"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"}
bad = {"bos_token": "<s>", "eos_token": "</s>",
       "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}
for name, cfg in (("正常", good), ("可疑", bad)):
    tpl, issues = check_config(cfg)
    print(f"{name}：指纹 {fingerprint(tpl) if tpl else '无'}，问题：{issues or '无'}")
```

```output
正常：指纹 368813595f46，问题：无
可疑：指纹 2f3f66657331，问题：['模板不认 add_generation_prompt：起手可能缺助手前缀', '模板不处理 tools：工具调用会退化成纯文本', '缺 pad_token']
```

指纹（抹平换行与行尾空白后的 sha256 前 12 位）适合做回归：存进模型清单，升级模型或框架后对一遍，变了就是模板被改过。

**检查二：看服务端生效的模板。** vLLM 的三个参数与默认值（`vllm/entrypoints/common/cli_args.py:89-98`）：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--chat-template` | `None` | 不填就用模型自带的；填路径或单行模板则覆盖 |
| `--chat-template-content-format` | `auto` | 消息内容按字符串还是 OpenAI 多段格式渲染 |
| `--trust-request-chat-template` | `False` | 不接受请求里自带的模板（安全默认） |

服务起来后，`/tokenizer_info` 返回服务端实际使用的 tokenizer 配置与 chat template。**这个端点默认不注册**：`enable_tokenizer_info_endpoint` 默认 `False`（`vllm/entrypoints/common/cli_args.py:179-181`），只有为真时 `vllm/entrypoints/serve/tokenize/api_router.py` 才挂上路由——所以启动时要加 `--enable-tokenizer-info-endpoint`，否则下面的 curl 直接 404：

```bash
curl -s localhost:8000/tokenizer_info | python -m json.tool | head -40
```

**检查三：逐 token 对比。** 同一段对话分别走服务端 `/tokenize` 与模型侧渲染，比 token id：

```bash
curl -s localhost:8000/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"你好"}],"add_generation_prompt":true}'

python - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/qwen3-8b")
print(tok.apply_chat_template([{"role": "user", "content": "你好"}],
                              add_generation_prompt=True, tokenize=True))
PY
```

两个序列应完全相同。差在前头通常是 BOS；差在末尾是 `add_generation_prompt` 没生效；中间差异是空白与换行——都不报错，只掉质量。

**什么时候会悄悄变：** 升模型版本、升框架、换量化权重、有人只换 `tokenizer.json` 修「乱码」。把「同一条对话的 token id 序列」写进回归用例，与精度回归一起跑（见 [验收测试]({{base}}/project/inference-deployment/acceptance/)）。

## 什么时候先量化

{{fig:model-prep-quantize|量化的决策顺序：先看显存装不装得下，再看是不是带宽受限，最后才谈精度。}}

用数字说话（8B 模型、批 1 解码、H100 带宽 3.35 TB/s）：

```python
def weights_gib(params, bytes_per_param):
    return params * bytes_per_param / 1024**3


P = 8e9
for name, b in [("fp16", 2), ("fp8", 1), ("int4 (AWQ)", 0.5)]:
    gib = weights_gib(P, b)
    step_ms = P * b / 3.35e12 * 1000          # 批 1 解码：读一遍权重
    print(f"{name:11s} 权重 {gib:5.1f} GiB，批 1 解码下限 {step_ms:5.1f} ms（约 {1000 / step_ms:5.0f} token/s）")
```

```output
fp16        权重  14.9 GiB，批 1 解码下限   4.8 ms（约   209 token/s）
fp8         权重   7.5 GiB，批 1 解码下限   2.4 ms（约   419 token/s）
int4 (AWQ)  权重   3.7 GiB，批 1 解码下限   1.2 ms（约   837 token/s）
```

再看装不装得下（激活与预留按 14 GiB 估，量级示例）：

```python
def fits(params, bytes_per_param, card_gib, act_gib=6, reserve_gib=8):
    return params * bytes_per_param / 1024**3 + act_gib + reserve_gib <= card_gib


for card in (24, 80):
    for name, b in [("fp16", 2), ("fp8", 1), ("int4", 0.5)]:
        ok = fits(8e9, b, card)
        print(f"{card} GiB 卡 × {name:4s}：{'装得下' if ok else '装不下'}")
```

```output
24 GiB 卡 × fp16：装不下
24 GiB 卡 × fp8 ：装得下
24 GiB 卡 × int4：装得下
80 GiB 卡 × fp16：装得下
80 GiB 卡 × fp8 ：装得下
80 GiB 卡 × int4：装得下
```

结论有三条：解码阶段是带宽受限，量化几乎线性地换来速度；预填充阶段是算力受限，权重量化的收益取决于有没有对应精度的内核；显存不够时量化是**必须**的，不是可选优化。

### 决策顺序与内核前提

按这个顺序问，顺序反了会白做：**显存装不下 → 量化是必须的，不是优化**（`fits()` 算例里 24 GiB 卡 × fp16 直接出局）；**装得下但解码慢 → 先看带宽账**；**预填充慢 → 权重精度的收益有限**（算力受限，判据是 Roofline，见 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)）；**精度敏感 → 先做 fp16 基线**。

第四个约束是内核：**精度降了不等于变快**。量化要走到对应硬件上的量化内核，没有对应内核时常见结果是启动失败或退回反量化再算的慢路径（随版本与后端变化，先在你的环境验证）；看启动日志的 `Backends selected for <模型>` 表（见 [单机部署]({{base}}/project/inference-deployment/nvidia-single/)）。另外 `--quantization` 默认 `None`：先读 `config.json` 的 `quantization_config`，没有就按 `dtype` 加载（`vllm/config/model.py:303-307`）——已量化的权重不要再手动指定。

## 精度怎么验

量化之后必须做精度回归，方法从粗到细：

1. **固定 prompt 的输出对比**：同一批输入，看输出是否明显退化。
2. **困惑度或任务集指标**：用你关心的任务集测一遍，和 fp16 基线比。
3. **逐项打开**：权重、激活、KV 三种量化分开开，定位是哪一种掉得最多。
4. **模板一起回归**：同一段对话对比 token id（见上节），量化权重与 tokenizer 常分开发布，错配很难发现。

## 许可证与合规

- 权重许可证决定能不能商用、能不能再分发、要不要署名；
- 有些模型对**输出**的使用有额外条款；
- 训练数据与出口管制在跨区部署时要单独确认。

这一项和性能无关，但它是唯一一个「上线后才暴露就来不及」的问题。

### 合规清单：下载前逐项打勾

| 检查项 | 问什么 | 去看哪里 |
| --- | --- | --- |
| 权重许可 | 能商用、能改、能再分发吗？要署名吗？ | 模型仓库的 `LICENSE` 与模型卡 |
| 附加条款 | 用户规模、允许场景、可接受使用政策 | 许可证正文（不同模型差别很大） |
| 输出与衍生 | 用它输出微调出的模型能否发布 | 许可证里的 derivative / output 条款 |
| 分发与镜像 | 能否打进你的镜像、能否转给客户 | redistribution 条款 |
| 数据与地区 | 训练数据来源、跨区部署限制 | 模型卡与公司合规流程 |

两条实践经验（不是法律意见，以你拿到的许可证文本为准；本页**未核实**任何具体阈值）：

- **同一家的不同模型可能用不同许可**，别用「上一版能商用」推断这一版；下载时记下 LICENSE 的哈希与日期。
- **「能否再分发」直接决定部署形态**：不允许再分发时权重只能放自己的存储随实例挂载、不能打进给客户的镜像（与 [环境基础]({{base}}/project/inference-deployment/env-basics/) 的「权重不进镜像」对照）。

**记录什么：** 五行足够——仓库与提交（或文件哈希）、权重哈希与分片大小、量化配置与回归结果、模板指纹与 tokenizer 版本、许可证与获取日期。

## 常见误区

1. **用 `.bin` 权重图省事。** 换成 safetensors。
2. **模板没核对就上线。** 质量下降很难归因。
3. **先量化再定基线。** 没有 fp16 基线，你不知道量化掉了多少。
4. **忽略许可证。** 合规问题不能靠回滚解决。
5. **只看文件大小就认为权重完整。** 截断的分片文件名还是对的；至少跑到 ④。
6. **量化之后不重测模板与特殊 token。** 量化权重与 tokenizer 常分开发布，错配很难发现。
7. **把许可证留到上线前。** 它最早决定能否分发、能否上镜像，是架构约束不是收尾工作。

下一步：[环境基础]({{base}}/project/inference-deployment/env-basics/) 把驱动、镜像与版本矩阵对齐。
