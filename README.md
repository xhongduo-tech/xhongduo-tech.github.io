# 徐鸿铎的个人联系页

公开站点只包含一个首页，列出 GitHub、邮箱和电话，不再提供博客文章或其他栏目。

线上地址：https://xhongduo-tech.github.io/

## 本地运行

```sh
npm ci
npm run docs:dev
```

## 检查与构建

```sh
npm test
npm run docs:check
npm run docs:build
npm run docs:preview
```

`docs/index.md` 是唯一公开 Markdown 页面。`scripts/check-content.mjs` 会拒绝额外公开页面，并核对三个联系方式链接。构建输出位于 `docs/.vitepress/dist`。

## 发布

推送 `source` 分支后，GitHub Actions 运行测试和构建，通过官方 Pages artifact 流程部署，并将 `main` 替换为生成文件镜像。

`drafts` 是 Git 忽略的本地私有目录，不属于公开站点，不要强制提交其中的文件。
