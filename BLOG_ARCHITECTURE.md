# 站点架构

本站是单页个人联系站点，不再包含博客发布流程。

## 公开页面

`docs/index.md` 使用 `layout: false`，只渲染姓名和三个联系链接。VitePress 负责静态构建、基础 HTML 与图标；`docs/.vitepress/theme/style.css` 提供响应式布局和系统深色模式。没有导航、搜索、专题数据、内容加载器或 Mermaid。

## 检查

`scripts/check-content.mjs` 确保 `docs` 中只有 `index.md`，并核对 GitHub、邮箱和电话链接。`scripts/homepage.test.mjs` 覆盖这一约束。`npm run docs:build` 在每次构建前执行同一检查。

## 部署

`source` 提交触发依赖安装、测试与构建。构建结果上传 Pages artifact，由独立 deploy job 部署到 GitHub Pages；`main` 同步替换为当轮生成文件镜像。旧文章和栏目地址不设置伪重定向。

## 私有目录

`drafts` 仅保留本地文件，不被站点读取，也不进入构建产物。不得强制提交其中的私人信息或凭据。
