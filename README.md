# 大模型研习录

一个大模型技术文章站点。首页直接呈现文章和 221 个有依赖关系的专题，右上角是带图标的 GitHub、邮箱和电话。没有主标题、介绍、项目、关于或其他展示栏目。

线上地址：https://xhongduo-tech.github.io/

## 内容结构

- `docs/index.md`：唯一首页。
- `docs/articles/`：经过核对的正式文章。
- `docs/.vitepress/data/topics.mjs`：86 个理论研究专题及其前置关系，扩展内容位于 `topic-extensions.mjs` 和 `topic-expert-extensions.mjs`。
- `docs/.vitepress/data/foundation-track.mjs`：16 个基础训练模块。
- `docs/.vitepress/data/paper-topics.mjs`：119 篇论文研读专题，元数据位于 `paper-catalog.json`。
- `drafts/`：Git 忽略的私有写作草稿，不进入站点。

每个专题定义核心问题、机制、实现、验证和前置专题。每篇公开文章必须归属一个专题，并分别提供问题、机制、实现、验证、结论和参考资料。

## 新建草稿

```sh
npm run note:new -- cache-equivalence --topic kv-cache-incremental-attention --title "缓存是否保持输出等价"
```

## 本地运行与检查

```sh
npm ci
npm run docs:dev
npm test
npm run docs:check
npm run docs:build
npm run docs:preview
```

检查器核对公开页面范围、文章元数据、内部链接和前置依赖；专题测试同时检查深度字段、跨主线关联和无环性。自动检查不能代替技术审阅。

## 发布

推送 `source` 后，GitHub Actions 运行测试和构建，通过 Pages artifact 部署，并将 `main` 替换为生成文件镜像。不要强制提交 `drafts` 中的私有文件。
