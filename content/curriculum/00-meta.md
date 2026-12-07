---
part: 0
title: 开篇：学习协议与工作台
subtitle: 先把方法和环境搭好，后面 10 个月才不会散架
---
## 0.1 学习协议：每天 5 小时怎么用 {pace=8}
> goal: 拥有一套可持续执行的节奏：学什么、怎么记、怎么验证、怎么复盘。
> lab: 建好个人笔记仓库，写下第一份「周计划 + 每日 checklist」模板。
### 时间切分
- 5 小时 = 4 小时知识点 + 1 小时动手/复盘，这本书的默认节奏
- 一个番茄钟 50 分钟学习 + 10 分钟休息，每天 4–5 个
- 上午学新知识、下午做练习的认知负荷分配
- 每周 5 天学习，周末完全休息的理由：睡眠对记忆巩固的作用
- 每周第 5 天留出 1 小时做周复盘
- 每月最后一天做月度回顾与计划修正
- 落后进度时的处理：压缩而不是堆积（跳过 ~ 标记的深水区，回头补）
### 学习方法
- 主动回忆（Active Recall）：合上书，用自己的话复述
- 间隔重复（Spaced Repetition）：1 / 3 / 7 / 21 天复习曲线
- 费曼技巧：把概念讲给一个假想的新手
- 推导 + 代码双验证：数学推导后立刻用代码数值验证
- 从具体到抽象：先跑通最小例子，再看一般化
- 刻意练习：每个模块给自己设一个「做不出来就不过关」的小任务
- 错题本：记录踩过的坑、理解错的点和最终原因
- 一个概念的「五层理解」：能背定义 → 能举例 → 能推导 → 能实现 → 能批判
### 记录与产出
- 笔记原则：原子化、可链接、用自己的话写
- 本站「章节页」打勾即进度，笔记写进 content/notes/ 即可随章节发布
- 每学完一章写一篇 300–800 字的博客，输出倒逼理解
- 代码仓库组织：一个知识点对应一个可运行最小脚本
- 图示优先：手画张量形状、数据流、计算图
- 用 Anki 或同类卡片管理易忘的公式和结论
- 避免「收藏即学会」：收集的资料必须在 48 小时内处理
### 节奏与心态
- 进度条陷阱：覆盖率不等于掌握度
- 遇到卡点的 25 分钟规则：先自己想，再查资料，再求助
- 从「懂一点」到「教得会」的时间预期
- 如何对抗拖延与学习倦怠
- 保持身体：久坐、眼睛、运动与睡眠的最低标准
- 把 10 个月拆成 3 个里程碑：看得懂 → 写得出 → 做得好

## 0.2 开发环境与工具链 {pace=10}
> goal: 本机具备从写代码、跑实验到记录结果的完整环境，且可复现。
> lab: 在新建的虚拟环境里跑通一个 PyTorch 小程序并把环境写入 requirements / lockfile。
### 操作系统与终端
- macOS / Linux / WSL2 的选择与取舍
- 终端、shell（zsh / bash）、dotfiles 管理
- 包管理器：Homebrew / apt
- 常用命令速查：ls cd cp mv rm find grep rg fd tree
- 管道、重定向与文本处理：| > >> xargs awk sed jq
- tmux / screen：断线不丢任务
- ssh 基础：密钥、config、端口转发、scp / rsync
### 编辑器与调试
- VS Code / Cursor / Neovim 的选择
- 远程开发：Remote-SSH、devcontainer
- Python 调试器 pdb / debugpy，断点与条件断点
- Jupyter：notebook 的适用与滥用
- Linters 与格式化：ruff、black、mypy
- 日志与 print 调试的边界：logging 模块基础
### Python 环境
- Python 版本管理：pyenv / uv / conda
- 虚拟环境：venv、virtualenv、conda env
- pip 与 requirements.txt、pyproject.toml
- 依赖锁定：uv lock / pip-tools / poetry
- 可复现环境的三要素：Python 版本、依赖版本、随机种子
- 常见坑：CUDA 与 PyTorch 版本匹配
### 容器与云
- Docker 基础：image、container、volume、Dockerfile
- 为深度学习写 Dockerfile 的注意点（基础镜像、CUDA、缓存层）
- docker compose 编排多服务
- 云 GPU 租用：按需 / 竞价 / 预留，成本对比
- 常用平台：Colab、Kaggle、AutoDL、Lambda、RunPod、各大云厂商
- 在云上跑长任务：nohup / tmux / 作业调度
- 数据与模型的存储：对象存储、Hugging Face Hub
### 实验管理
- 实验记录：Weights & Biases / TensorBoard / MLflow 的作用
- 配置管理：argparse、Hydra、YAML 配置
- 随机性控制：seed、cudnn deterministic、非确定性来源
- 目录约定：data / configs / src / runs / notebooks
- 结果表格化：把每次实验记录为一行

## 0.3 读论文与信息获取 {pace=8}
> goal: 能高效读懂一篇论文、判断其价值，并持续跟踪领域进展。
> lab: 精读 Attention Is All You Need，按三遍法写出 1 页摘要和 3 个未解问题。
### 读论文方法
- 三遍读法：鸟瞰 → 抓结构 → 复现细节
- 先看摘要、图表和结论，再看方法
- 抽取论文的「一句话贡献」「关键假设」「实验设置」「局限」
- 区分 claim 与 evidence：哪些结论有对照实验支持
- 识别常见的论文水分：弱基线、调参不对等、cherry-picking
- 读技术报告（Technical Report）与读学术论文的差异
- 阅读公式的技巧：先看维度，再看含义
- 读代码比读论文更诚实：论文与官方实现对照
### 信息来源
- arXiv 与 cs.CL / cs.LG / cs.AI 分类
- Hugging Face Papers 与 Daily Papers
- 顶会：NeurIPS、ICML、ICLR、ACL、EMNLP、NAACL、CVPR
- 系统会议：OSDI、SOSP、MLSys、ASPLOS
- 官方博客与技术报告：OpenAI、Anthropic、Google DeepMind、Meta、DeepSeek、Qwen
- 社区：X(Twitter)、Reddit r/LocalLLaMA、知乎、Hacker News
- 开源仓库趋势：GitHub Trending、Hugging Face Models
- 信息订阅：RSS、newsletter、论文推荐工具
### 知识管理
- 论文笔记模板：问题 / 方法 / 实验 / 启发 / 疑问
- 引用管理：Zotero 基础
- 个人知识库：Obsidian / Markdown 仓库
- 建立「术语表」：每个新词一句定义 + 一个链接
- 维护「论文地图」：按主题和时间线组织论文
- 复现论文的最低标准：同数据、同指标、误差范围内一致
### 评判与取舍
- 如何判断一个方向是热点还是长期价值
- 区分工程技巧、算法创新与规模效应
- 信息过载下的取舍策略：只追 20% 的关键论文
- 避免被营销话术误导：benchmark、demo 与真实可用性的差距
