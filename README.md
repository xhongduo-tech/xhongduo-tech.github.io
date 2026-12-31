# xhongduo-tech.github.io — 把博客写成一本书

> [**LLM 全书 · From Zero to Frontier**](https://xhongduo-tech.github.io/book/) 共五卷、15 个部分、145 章、472 节，涵盖 3,655 个知识点。
> 站点：<https://xhongduo-tech.github.io>

[各卷正文与知识点覆盖情况](docs/BOOK_PROGRESS.md) 由 `python tools/book_progress.py` 更新。另见[全书进阶审校与复现入口](docs/BOOK_REVIEW.md)。

[逐章审校记录](docs/BOOK_CHAPTER_REVIEW.md) · [技术目录与补充方向](docs/TECHNICAL_COVERAGE.md)

## 特性

- **随文图练**　3,655 个知识点各有带编号的图解，合计 10,965 道基础、应用和进阶练习。正文默认保留图解，按需展开练习，用「Aa」也可以一次展开所有题目。点开单题查看参考答案。整书打印时展开答案。[编写与校验说明](docs/POINT_STUDIES.md)

- **大纲即数据**：`content/curriculum/*.md` 是唯一事实来源（同一 Part 可拆成 `05-*.md` + `05b-*.md` 多个文件，按文件名合并）。每个 `- 知识点` 自动生成章节页里的一个要点、搜索索引条目，以及学习计划里的时间块。
- **分卷阅读**　[Books](https://xhongduo-tech.github.io/book/) 展示大模型系列书架。点封面进入分卷目录，选择「全部章节」可跨卷搜索。卷序沿用 `site.yml` 的 `book.volumes`，例如 `/book/#vol-3` 打开第三卷。
- **自动排期**：按章节 `pace`（分钟/点）与单点 `~N` 覆盖，把知识点顺序装入「天」（每天 4h 学 + 1h 动手），每 5 天一周。
- **阅读设置**　书籍、论文解读和项目正文的「Aa」共用字号、宋体或黑体、三档行距和明亮、暖纸、夜读配色。明暗主题跟随全站，暖纸用于阅读区。阅读设置及各章、节的段落位置保存在当前浏览器，点「继续阅读」恢复。正文右侧展示本节提纲和进度，窄屏点菜单打开目录。
- **全屏阅读**　封面、章首页、小节页均可进入。默认宽屏双页、窄屏单页，支持左右键、空格、点页边或触摸滑动翻页，也可切换成上下滚动。手机翻页模式下可拖动底栏跳到本节任意一页。在图表、公式和代码中横滑只移动该区域。用 `Home/End` 跳到本节首尾，`M` 切换模式，`T` 打开目录，`F` 全屏，`+/-` 调整字号，`Esc` 退出。网址带 `?read=1` 会直接进入阅读器。
- **图表与代码**　点插图、独立公式或宽表格旁的展开按钮，可单独缩放查看。公式下方可展开和复制 LaTeX。普通阅读页的代码栏可切换换行、放大或复制，复制时保留原始缩进和行尾。
- **下载 PDF**　[下载全书](https://xhongduo-tech.github.io/llm-book.pdf) 或[选择卷、章](https://xhongduo-tech.github.io/book/pdf/?choose=1)。小节页面也可单独导出。打印版使用 A4 纸张，展开深入讲解和练习答案，互动组件显示为静态示例。部署时由 `python tools/make_pdf.py --with-volumes` 使用无头 Chrome 排版全书和各卷。卷、篇、章、节均有书签。手机从目录下载时只取所选 PDF，分章导出才在浏览器中排版。
- **首页**　展示全书、精读与专题阅读入口，用注意力、缓存、量化、延迟四个问题串起章节、论文和实验。旧开篇材料在 `content/drafts/opening/`，原章、节地址自动跳到第一课。
- **全站搜索**：`/` 或 `Ctrl/⌘+K`，可检索知识点、案例、论文导读、阅读路线、项目与章末实验。默认加载目录索引，选择「批注全文」后按需加载完整批注。
- **三个入口**：`book`（读书）、`article`（读论文）、`project`（GitHub 公开项目），首页 `/` 交错展示各类内容。
- **读论文**　[论文精读](https://xhongduo-tech.github.io/article/) 以论文首页平铺展示。可按研究方向、批注范围和阅读层次筛选，分页与筛选条件保存在网址中。[我的阅读路线](https://xhongduo-tech.github.io/article/#paths) 用同一个图书馆问答案例串起语言表示、训练与对齐、检索与验证、推理部署。主线选文、顺序和导读在 [reading-main.yml](content/reading-main.yml) 中统一维护。相关论文和书稿里的专题对读保留了原有的推演练习。来源索引保留版本和对读任务，推导笔记收录公式与代码。点击论文会尝试进入浏览器全屏。直接访问链接或浏览器限制全屏时，阅读区仍占满网页。鼠标移到顶部、轻触顶部短横条或按 Tab 可唤出工具栏，切换解读、对照和原文视图。左右对照时，拖动分界线调整栏宽，双击恢复默认比例。浏览器会记住设置。滚动原文或解读，另一栏会自动跟随。逐段精读按批注定位，专题精读按页定位。「更多」中可关闭「原文与解读双向同步」、调整缩放、切换标注或打开本地 PDF。查看有定位的批注时，选「选区」可按标注宽度缩放原文。[导读角标](docs/PAPER_ANNOTATIONS.md) 可直达原文图表、公式和段落。个人笔记保存在浏览器，可按篇导出。
- **Projects**　[项目页](https://xhongduo-tech.github.io/project/) 仅展示作者选定的公开 GitHub 仓库，目前留空。算力服务器、大模型推理算法与部署实战及其动手实验归入 Books，相关论文路线归入 Papers。从章节页可进入[章末实验](https://xhongduo-tech.github.io/book/#labs)和[毕业项目](https://xhongduo-tech.github.io/book/#capstones)，已读标记与练习状态保存在本机浏览器。
- **一套内容**：大纲里的每一小节就是书里的一篇文章，写在 `content/book/<章>/<序号>.md`；目录、章节页里的知识点都是链接，直达文章对应位置。文章支持 KaTeX 公式、内联 SVG 图（可逐步动画）、可拖动的小实验、公式分步高亮、可折叠的「深入」块，代码由 `tools/verify_notes.py` 实跑校验。写作规范见 `docs/WRITING_STANDARD.md`。
- **静态部署**：无框架、无打包器、无第三方统计；明暗主题；RSS、sitemap、404。KaTeX、PDF.js 和字体随站点分发，原文 PDF 按来源加载。
- **构建与发布**：Python 静态生成器 + GitHub Actions → GitHub Pages。

## 目录结构

```text
.
├── content/
│   ├── curriculum/    # 全书大纲（00-meta.md … 15b-projects-2026.md）
│   ├── book/          # 书的正文：<章 slug>/<小节序号>.md + figs/*.svg（1-1/1.md = 1.1.1）
│   ├── articles/      # 读论文：论文笔记 YYYY-MM-DD-slug.md
│   ├── projects/      # Books 的实验 <slug>.md 与专题 topics/<slug>/
│   ├── drafts/        # 暂不发布的草稿
│   └── pages/         # 其他独立页面（可选）
├── templates/         # Jinja2 模板
├── static/            # CSS / JS
├── tools/
│   ├── curriculum.py  # 大纲解析 + 排期器
│   ├── build.py       # 静态站点生成器
│   ├── make_pdf.py    # 用无头 Chrome 把整本书渲染成 dist/llm-book.pdf
│   ├── check_links.py  # 校验构建产物中的站内链接、锚点和索引
│   ├── study.py        # 排入逐知识点的图解与分层练习
│   ├── audit_studies.py # 对照大纲与正文检查图练
│   └── verify_notes.py # 实跑书稿、论文、项目里的 Python 代码块
├── site.yml           # 站点与学习节奏配置
└── .github/workflows/deploy.yml
```

## 本地开发

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install numpy==2.3.5 "pydantic>=2,<3"  # Python 3.12 示例，10.2 用 Pydantic 2
# 如需一并运行使用 PyTorch 的可选对照，另装 torch。大型实验按各章说明单独配置。

python tools/check_research.py --quiet  # 核对专题资料、插图和链接
python tools/build.py --check   # 校验大纲并打印统计
python tools/audit_manuscript.py # 检查节间链接、来源、环境、输出与练习
python tools/verify_notes.py     # 仅对可信的本地稿件运行，会执行带 ran 的 Python 示例
python tools/verify_paper_examples.py  # 仅用于可信精读稿，复算默认示例，需先安装示例依赖
python tools/build.py           # 构建到 dist/，自动检查链接和索引
python tools/check_links.py      # 可选，单独复查已生成的站点
python -m pip install -r requirements-pdf.txt  # 本地导出或运行 WebKit 阅读检查
python tools/make_pdf.py --with-volumes  # （可选）用 Chrome 导出全书与五个分卷，校验分级书签后更新下载清单
python -m http.server -d dist 8000
```

本地站点启动后，可在另一个终端执行以下检查。测试使用 WebKit 模拟 iPhone 的尺寸、触控和安全区，检查代码换行、向量拖动、图表公式缩放、分卷下载入口、分章排版、PDF 分屏、项目目录、输入法组合输入、可视高度变化、前后台切换与历史返回。系统键盘、浏览器工具栏及屏幕旋转动画还需在真机核对。

```bash
python -m playwright install webkit
python tools/check_mobile_reading.py
python tools/check_lab_models.py  # 遍历交互参数，复核图表、基线和重置。仅在可信构建上运行
```

## 字体

屏幕阅读正文使用 Source Serif 4 和思源宋体，界面使用 Inter 和系统中文黑体，并以思源黑体补字，代码使用 JetBrains Mono。网页字体子集和 OFL 许可随站点分发。新章节出现字形不一致时，将 [思源宋体 SC Regular](https://github.com/adobe-fonts/source-han-serif/releases/tag/2.003R) 的 SourceHanSerifSC-Regular.otf 与 [思源黑体 SC Medium](https://github.com/adobe-fonts/source-han-sans/releases/tag/2.005R) 的 SourceHanSansSC-Medium.otf 放在同一目录，安装 `fonttools[woff]`，运行 `python tools/subset_reader_fonts.py 字体目录`。脚本保留原有字符，增补稿件与界面用字，重命名后的字体为 BookSong 和 BookHei。

打印页使用 `print-cjk.woff2`。更新打印页、[Noto Serif SC](https://github.com/google/fonts/tree/main/ofl/notoserifsc) 与 [Inter](https://github.com/google/fonts/tree/main/ofl/inter) 子集时，将原版可变字体放在同一目录，运行 `python tools/subset_fonts.py 字体目录`。常规构建无需下载字体。

## 首页与插图

- `templates/home.html` 和 `static/css/site.css` 控制首页。全站沿用同一套主题、搜索和本机书签。
- 首页每类最多展示 3 项。书稿优先显示 `featured` 数值较小的已成文小节，同值按书内顺序排列，论文和实验按日期倒序取。书稿可在 front matter 填写 `summary` 和 `art`，自定义小图见 `templates/_thumb.html`。
- `python tools/make_landscape.py` 生成首页的示意曲面，`python tools/make_figs_vectors.py` 生成 1.1.2 的插图。生成的 SVG 一并保留在仓库，常规构建无需重绘。
- 正文中的站内链接写成 `[链接文字]({{base}}/book/1-1/s2/#n03)` 可以适配不同部署前缀。章节编号与小节顺序决定网址，增补内容时要留意已有链接。
- 详情见 [站点审阅记录](docs/SITE_REVIEW.md)。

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
- 工程专题放在 `content/projects/topics/<slug>/`。用 `topic.yml` 定义分组与顺序，`<页面 id>.md` 编写正文，`figs/` 存放插图。页面会自动加入专题目录、站内搜索和站点地图。
- 专题实验：`content/projects/<slug>.md`，front matter 含 `title / date / status（idea|doing|done）/ summary / stack / repo / chapters`。动手实验另填 `ran` 和 `lab`，参见 [KV 分块实验](content/projects/kv-blocks.md)。`lab.predict` 包含预测题、选项、从 0 开始的答案序号和解释，`lab.order` 决定学习顺序，`topic` 和 `related` 指向工程专题及文章，`minutes` 为预计操作时间，`source` 为精读稿编号。构建会按顺序合并 Python 代码块供下载，可用 `python tools/verify_notes.py content/projects/*.md` 核对各段输出。
- 书的正文：`content/book/<章 id 用 - 连接>/<小节序号>.md`，例如 1.1.1 → `content/book/1-1/1.md`；每个知识点对应一个 `## 标题 {#nNN}`，写完后运行 `python tools/verify_notes.py --write` 填充真实输出。
- 节奏参数在 `site.yml` 的 `book:` 下修改，重新构建后计划自动重排。

## 部署

推送到 `main` 即触发 `.github/workflows/deploy.yml`。首次需在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。

## 前沿实验

书中的前沿实验将 11 个书中问题与论文证据、工程文章和动手实验对应起来。分组与目标见 [frontiers.yml](content/frontiers.yml)，各实验的复核记录见[书稿索引](docs/BOOK_FRONTIERS.md)。

## 维护论文精读

[专题精读稿](content/close-reads/)沿用来源索引中固定的 PDF 版本。字段和离线核对方法见[专题精读的页码与稿件](docs/PAPER_ANNOTATIONS.md#专题精读的页码与稿件)。

[原文自读与笔记](https://xhongduo-tech.github.io/article/?study=all#sources)支持按页跳转、逐页保存笔记和导出带原文页码的 Markdown 文件。笔记只保存在当前浏览器，按文献和版本隔离。自读页的教学算例用于练习读表、推导和对照方法，不计入独立精读稿。固定版本、页数、文件摘要与定位见 [source-pages.json](content/source-pages.json)。

[精读顺序与分卷覆盖情况](docs/PAPER_PROGRESS.md) 由 `python tools/paper_progress.py` 更新。

[专题精读](docs/PAPER_ANNOTATIONS.md)在方法、证据和边界之间插入一段复核。点「复核」会打开编辑选定的原文位置，可以重算差值、核对对照条件或检验假设。正文与自测答案引用其他页时，下方的「对照」可以直接跳转。改动复核稿后，用 `python tools/index_paper_values.py 原文缓存目录 --checks --write` 重建定位，再用 `python tools/check_close_reads.py 原文缓存目录` 验证。

专题精读的「页内查找」按证据段里的小数定位到 PDF 字形。只收录在指定物理页上唯一出现、至少有三位数字且能可靠取框的值，每段最多三个。数字匹配只帮助定位，读表时仍需对照行列名、量纲和实验条件。切换页面清除高亮。安装 `requirements-pdf.txt` 后，运行 `python tools/index_paper_values.py 原文缓存目录` 复核，核对版本后加 `--write` 更新 [数字索引](content/paper-values.json)。

每份 `content/papers/<arXiv、PMLR 或 ACL 编号>.yml` 固定原文版本和 SHA-256。可参照 [Transformer](content/papers/1706.03762.yml) 添加学习问题、讲解、练习和解答。每条批注的 `id` 是固定的正整数，旧链接、阅读位置与本地笔记都按它对应。插入批注时用未使用的新编号，按页码和原文阅读顺序排布，保留已有编号。每条批注的 `page` 从 PDF 物理第一页开始，`box` 依次记录左上角横坐标、纵坐标、宽和高，单位为整页百分比。更换版本后重新核对图表、实验设置和每个位置。

每篇的 `primer` 给出前置概念，`focus` 精确对应一个批注标题。在这里用 `diagram` 写三至五步图解，格式为 `名称~说明|名称~说明|名称~说明`，用 `derive` 写可复算的推导。标出原文数据、假设与结论的适用范围。`related` 用引号包住另一篇的文件主名，`bridge` 解释两篇研究问题之间的联系。跨篇路线见 [reading-paths.yml](content/reading-paths.yml)。每条路线按文件中的顺序生成锚点，新增路线放在文件末尾。每条路线写明书节 `section`、可选专题 `research` 和独立练习 `practice`。先写可独立作答的 `question`，再给出推理过程 `answer`，最后用 `boundary` 交代改变哪些条件会影响结论。选定任一篇的「对读与自测」可回到对应路线。可交互的教学算例位于 [paper-labs.js](static/js/paper-labs.js)。

构建时会校验章号、页码顺序、批注类型、固定编号、图解结构、公式定界符、关联目标和坐标。安装 `requirements-pdf.txt` 后可用 `python tools/check_papers.py` 对照本机 `.paper-cache/<编号>v<版本>.pdf` 检查文件摘要、页数和框内是否有文字。无可提取文字的图形区域会按坐标渲染并检查像素。图片和表格还要人工对照。arXiv 和 PMLR 原文只保留在本机，不随仓库、构建或站点分发。PMLR 稿的 `proceedings` 使用去掉 `.html` 的论文详情页地址。ACL 出版物按[各自的许可](static/acl/README.md)用于非商业教学，以会议编号为文件名，在构建时检查完整性。商业部署前须移除限制商业使用的文件及对应本地引用。网站使用本地打包的 PDF.js 加载原文，若加载失败可选用同一版本的本机文件。

[逐段精读](https://xhongduo-tech.github.io/article/?depth=full) 由 `scope` 字段标识，逐篇写明正文、附录、公式、图表和排除项。逐段稿须附 `experiment`，选段稿可独立补充此字段，说明教学对照中的控制变量、预期结果与适用范围。把可运行代码放进 `implementation`，并在注释中列出所需依赖。构建仅检查 Python 语法，发布前需在本地核对断言和输出。后续研究以 `sources_extra` 列出题名 `title` 和原文链接 `url`。

[来源分组](content/source-topics.yml) 用来源标识记录专题问题和阅读优先级。[题名数据](content/source-titles.json) 记录来源索引的题名和作者，取自 arXiv 的 Atom 接口以及 ACL Anthology、PMLR 页面中的引用元数据。书内简称与关联章号仍从各章资料区读取。补充新来源时，先按作者和完整题名核查会议版与预印本，在 `tools/papers.py` 的 `EDITIONS` 中登记已确认的映射。精读稿上线后按稿件的固定版本显示标题。[优先拓展](https://xhongduo-tech.github.io/article/?level=priority)收录优先阅读的拓展论文。[优先来源](https://xhongduo-tech.github.io/article/?queue=priority#sources)包括核心与优先拓展，可从[专题精读](https://xhongduo-tech.github.io/article/?depth=专题)查看按页定位的方法、证据、边界与自测，另列[已撤回来源](https://xhongduo-tech.github.io/article/?status=withdrawn#sources)。

[对读任务](content/source-tasks.yml) 把进阶和专题来源按可比较的问题编组。每组填写问题 `task`、类型 `kind`、前置精读文件主名 `primer` 和来源标识列表 `papers`。列表首项用作分享链接的组标识。补写精读后保留原分组和首项，让[已配精读的对读来源](https://xhongduo-tech.github.io/article/?study=all&status=yes#sources)仍可按同一问题查阅。发布前运行 `python tools/paper_progress.py` 更新各卷、阅读次序和对读任务的覆盖情况。
