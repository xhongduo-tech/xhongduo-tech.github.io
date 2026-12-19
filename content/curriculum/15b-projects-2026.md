---
part: 15
title: 工程化与毕业项目
subtitle: LLMOps、评估闭环、成本与组织 —— 并用六个递进的项目把整本书串起来
---
## 15.5 追加项目：2026 前沿能力实战 {pace=20}
> goal: 用四个小型项目把 2026 年新增的前沿内容（混合注意力、Skills + MCP、harness、安全评测）落到可运行的代码上。
> lab: 至少完成其中两个项目，并为每个项目写一页复盘：目标、设计、结果、失败案例与下一步。
> verified: 2026-12-20
> src: [Qwen2.5](https://arxiv.org/abs/2412.15115) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [Gemma 4](https://huggingface.co/google/gemma-4-31B-it) · [配置更新日历](https://www.rfc-editor.org/rfc/rfc5545) · [Agent Skills](https://agentskills.io/specification) · [MCP 工具](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [MCP 授权](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) · [Qwen2.5 量化文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) · [llama.cpp 服务](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/server/README.md) · [SQLite 事务](https://docs.python.org/3.12/library/sqlite3.html) · [幂等请求](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) · [风险管理](https://www.nist.gov/itl/ai-risk-management-framework) · [OWASP 提示注入防护](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [Qwen2.5-7B 模型卡](https://huggingface.co/Qwen/Qwen2.5-7B) · [V4-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
### 项目 A · 从五份配置估算解码开销
- 选 5 个开放模型，从 config.json 与技术报告抽取结构化字段，生成对比表
- 脚本化计算每个模型在 128K / 1M 上下文的 KV 缓存与每 token 激活算力
- 用一页文字解释表中三个最反直觉的数字
- 把表格与脚本放入仓库，并设置每月一次的更新提醒
### 项目 B · 同一张配送卡，三种技能和工具组合
- 选一个真实工作流（如周报整理、日志排障、数据清洗）
- 先写成 Agent Skill，再把其中的确定性步骤提取为 MCP 工具
- 为同一任务写 20 条测试，比较"仅技能 / 仅工具 / 两者组合"
- 记录上下文 token、通过率与失败类型
### 项目 C · 从一次丢失的回执恢复任务
- 为写文件、运行命令等动作设计权限分级与审批，在离线模拟中验证
- 加入检查点与断点续跑，并做故障注入测试（强制中断、网络失败）
- 完成判据由外部测试给出，而不是模型自述
- 输出一份轨迹回放与审计报告
### 项目 D · 用无害标记检验助手的资料隔离
- 用 10 条无害标记模拟网页、邮件、工单与文件的间接指令干扰
- 测量干扰造成的失误率，比较整条拒绝和字段隔离
- 用未参与设计的新样式与缺失证据复验，检查防御能否继续成立
- 总结防御的成本：误拒率、延迟与实现复杂度
