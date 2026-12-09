# xhongduo-tech.github.io — 把博客写成一本书

> **LLM 全书 · From Zero to Frontier**：3600+ 个知识点、142 章、16 个部分，按「每天 5 小时 × 每周 5 天」排成约 44 周的学习计划。
> 站点：<https://xhongduo-tech.github.io>

## 特性

- **大纲即数据**：`content/curriculum/*.md` 是唯一事实来源（同一 Part 可拆成 `05-*.md` + `05b-*.md` 多个文件，按文件名合并）。每个 `- 知识点` 自动生成章节页里的一个要点、搜索索引条目，以及学习计划里的时间块。
- **真正的书**：`/book/` 是封面 + 印刷风目录（罗马数字部分号、点线引导、折合页码）；点进一章是**章首页**（章名、学完能做到、带页码的小节目录），点进一节是**书页**（页眉、页脚、页码、上一节/下一节）。读书时**没有任何打勾、进度条**，纯阅读；还没写的小节也有页面，显示大纲和“待撰写”。
- **自动排期**：按章节 `pace`（分钟/点）与单点 `~N` 覆盖，把知识点顺序装入「天」（每天 4h 学 + 1h 动手），每 5 天一周。
- **全屏阅读**：书的封面、章首页、小节页都有「⛶ 全屏阅读」（点封面也行）。阅读器是一本摊开的书：宽屏左右两页、窄屏单页，正文被排成一页一页，**← → / 空格 / 点页边 / 触摸滑动**翻页，带 3D 翻页动画；也可切到「滚动」模式上下滑动，读完一节自动接下一节。字号 A−/A+、明暗主题、目录抽屉、浏览器全屏（F）、记住读到哪一节。快捷键：`← →` 翻页，`Home/End` 本节首尾，`M` 切换翻页/滚动，`T` 目录，`F` 全屏，`+/-` 字号，`Esc` 退出。网址带 `?read=1` 会直接进入阅读器（刷新不丢）。
- **下载 PDF**：每个小节 / 每章 / 全书都能导出。`/book/pdf/` 把选中的内容拼成一份 A4 文档（「深入」块全部展开、带页码），点「打印 / 另存为 PDF」即可；部署时 `tools/make_pdf.py` 会用无头 Chrome 预先生成整本书 `/llm-book.pdf`（`python tools/make_pdf.py` 本地也能跑），有这个文件时「全书」按钮直接下载。
- **首页三段**：终端风简介（`cat README.md`）；GitHub 风格的**阅读热力图**（在某一节停留约 15 秒就记入当天，只存在本机浏览器的 `localStorage`：`xhd.act.v1`）；全书**知识拓扑图**（16 个部分按先修关系连线，悬停高亮先修链 / 后续链，章的颜色深浅 = 知识点多少，已成文的章实心；先修关系在 `tools/build.py` 的 `TOPO_DEPS`）。旧的 `/plan/`、`/about/` 会跳转到首页。
- **全站搜索**：`/` 或 `Ctrl/⌘+K`，客户端检索全部知识点、章节、论文笔记与项目。
- **三个入口**：`book`（读书）、`article`（读论文）、`project`（做项目），首页 `/` 是简介、阅读热力图与知识拓扑。
- **读论文**：`/article/` 是 `ls -lt | grep` 风格的列表（j/k 移动、f 过滤）；笔记页带 git-log 式元信息、**论文卡片**（front matter 的 `papers`）、阅读进度、TL;DR 与相关章节反链（`chapters: ["5.10"]`）。
- **做项目**：`/project/` 汇总三类东西——你自己的项目记录（`content/projects/*.md`，带状态/技术栈/仓库）、书中 15.4/15.5 的毕业项目（可标记 未开始/进行中/已完成）、142 个章末实验（可勾选）。这些状态存在本机浏览器。
- **一套内容**：大纲里的每一小节就是书里的一篇文章，写在 `content/book/<章>/<序号>.md`；目录、章节页里的知识点都是链接，直达文章对应位置。文章支持 KaTeX 公式、内联 SVG 图（可逐步动画）、可拖动的小实验、公式分步高亮、可折叠的「深入」块，代码由 `tools/verify_notes.py` 实跑校验。写作规范见 `docs/WRITING_STANDARD.md`。
- **零运行时依赖**：无框架、无打包器、无第三方统计；明暗主题；RSS、sitemap、404。
- **构建与发布**：Python 静态生成器 + GitHub Actions → GitHub Pages。

## 目录结构

```text
.
├── content/
│   ├── curriculum/    # 全书大纲（00-meta.md … 15b-projects-2026.md）
│   ├── book/          # 书的正文：<章 slug>/<小节序号>.md + figs/*.svg（1-1/1.md = 1.1.1）
│   ├── articles/      # 读论文：论文笔记 YYYY-MM-DD-slug.md
│   ├── projects/      # 做项目：项目记录 <slug>.md
│   ├── drafts/        # 暂不发布的草稿
│   └── pages/         # 其他独立页面（可选）
├── templates/         # Jinja2 模板
├── static/            # CSS / JS
├── tools/
│   ├── curriculum.py  # 大纲解析 + 排期器
│   ├── build.py       # 静态站点生成器
│   ├── make_pdf.py    # 用无头 Chrome 把整本书渲染成 dist/llm-book.pdf
│   └── verify_notes.py # 实跑正文里的 Python 代码块
├── site.yml           # 站点与学习节奏配置
└── .github/workflows/deploy.yml
```

## 本地开发

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tools/build.py --check   # 校验大纲并打印统计
python tools/build.py           # 构建到 dist/
python tools/make_pdf.py        # （可选）生成 dist/llm-book.pdf，需要本机有 Chrome 且能联网加载 KaTeX
python -m http.server -d dist 8000
```

## 大纲语法

```markdown
---
part: 5
title: Transformer 架构精讲
subtitle: 一句话
---
## 5.2 自注意力机制 {pace=14}          # 章：id、标题、默认每点分钟数
> goal: 学完能做到什么
> lab: 一个 60 分钟内可完成的动手实验
> verified: 2026-12-07                 # 可选：最近核对日期（章首显示「核对」章）
> src: [名称](url) · 纯文本来源        # 可选：参考资料，以 · 分隔
### 直觉与公式                          # 小节（不要手写编号）
- 知识点                               # 耗时 = pace
- 更重的知识点 ~25                      # 行尾 ~N：单独指定 N 分钟
```

知识点 ID = `sha1(章节 id + 文本)[:8]`：调整顺序不丢进度，改措辞视为新条目。同一章内文本不能重复。

## 写作

- 论文笔记：`content/articles/2026-01-01-title.md`，front matter 含 `title / date / tags / summary / papers`（`title / authors / venue / url`），需要公式加 `math: true`，需要流程图加 `mermaid: true`，`chapters: ["5.10"]` 关联书中章节。
- 项目记录：`content/projects/<slug>.md`，front matter 含 `title / date / status（idea|doing|done）/ summary / stack / repo / chapters`。
- 书的正文：`content/book/<章 id 用 - 连接>/<小节序号>.md`，例如 1.1.1 → `content/book/1-1/1.md`；每个知识点对应一个 `## NN 标题 {#nNN}`，写完后运行 `python tools/verify_notes.py --write` 填充真实输出。
- 节奏参数在 `site.yml` 的 `book:` 下修改，重新构建后计划自动重排。

## 部署

推送到 `main` 即触发 `.github/workflows/deploy.yml`。首次需在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
