# xhongduo-tech.github.io — 把博客写成一本书

> **LLM 全书 · From Zero to Frontier**：3600+ 个知识点、142 章、16 个部分，按「每天 5 小时 × 每周 5 天」排成约 44 周的学习计划。
> 站点：<https://xhongduo-tech.github.io>

## 特性

- **大纲即数据**：`content/curriculum/*.md` 是唯一事实来源（同一 Part 可拆成 `05-*.md` + `05b-*.md` 多个文件，按文件名合并）。每个 `- 知识点` 自动生成章节页复选框、搜索索引条目、打卡点阵中的一个点和学习计划中的时间块。
- **真正的书**：`/book/` 是封面 + 印刷风目录（罗马数字部分号、点线引导、折合页码）；章节页是带页眉页脚的书页，带「2026」标记的章写明核对日期与参考资料。
- **自动排期**：按章节 `pace`（分钟/点）与单点 `~N` 覆盖，把知识点顺序装入「天」（每天 4h 学 + 1h 动手），每 5 天一周。
- **每日打卡**：About 页的三张点阵图——学习日矩阵（218 天）、真实日期热力图、知识点点阵（逐点对应目录）；当天任务面板可逐点勾选或一键打卡；纯前端 `localStorage`，支持导出 / 导入 JSON；设置开始日期后可对账「落后 / 领先」（周末自动跳过）。旧的 `/plan/` 会跳转到这里。
- **全站搜索**：`/` 或 `Ctrl/⌘+K`，客户端检索全部知识点、章节与文章。
- **博客（终端风）**：`/posts/` 是 `ls -lt | grep` 风格的列表（j/k 移动、f 过滤）；文章页带 git-log 式元信息、阅读进度、代码语言标签、TL;DR 与相关章节反链（front matter 里写 `chapters: ["5.10"]`）。
- **笔记**：`content/notes/<章节>.md` 给任意章节追加长篇笔记（KaTeX 公式、Mermaid、代码高亮）。
- **零运行时依赖**：无框架、无打包器、无第三方统计；明暗主题；RSS、sitemap、404。
- **构建与发布**：Python 静态生成器 + GitHub Actions → GitHub Pages。

## 目录结构

```text
.
├── content/
│   ├── curriculum/    # 全书大纲（00-meta.md … 15b-projects-2026.md）
│   ├── notes/         # 章节笔记，文件名 = 章节 slug，例如 5-2.md 对应 5.2
│   ├── posts/         # 博客文章 YYYY-MM-DD-slug.md
│   └── pages/         # 独立页面（about …）
├── templates/         # Jinja2 模板
├── static/            # CSS / JS
├── tools/
│   ├── curriculum.py  # 大纲解析 + 排期器
│   └── build.py       # 静态站点生成器
├── site.yml           # 站点与学习节奏配置
└── .github/workflows/deploy.yml
```

## 本地开发

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tools/build.py --check   # 校验大纲并打印统计
python tools/build.py           # 构建到 dist/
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

- 新文章：`content/posts/2026-01-01-title.md`，front matter 含 `title / date / tags / summary`，需要公式加 `math: true`，需要流程图加 `mermaid: true`，`chapters: ["5.10"]` 关联书中章节。
- 章节笔记：`content/notes/<id 用 - 连接>.md`，例如第 `10.3` 章 → `10-3.md`。
- 节奏参数在 `site.yml` 的 `book:` 下修改，重新构建后计划自动重排。

## 部署

推送到 `main` 即触发 `.github/workflows/deploy.yml`。首次需在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
