# 站点协作规范

这是一个单页个人联系站点，不再维护公开博客栏目。

## 公开内容

- `docs/index.md` 是唯一公开页面，只包含姓名“徐鸿铎”和 GitHub、邮箱、电话三项联系方式。
- 不恢复文章、专题、项目、关于、导航、搜索、学习地图、进度或 Git 活动页面。
- GitHub 链接为 `https://github.com/xhongduo-tech`，邮箱为 `xuhongduo_1999@qq.com`，电话显示为 `+86 15510602710`，拨号链接为 `tel:+8615510602710`。
- 修改联系方式时同步更新 `scripts/check-content.mjs` 和 `scripts/homepage.test.mjs`。

## 私有内容

`drafts` 默认被 Git 忽略，仅作本地存储，不进入公开站点、浏览器数据或部署工作流。不要强制添加私有草稿、年度计划、求职记录、单位资料、凭据或外部备份。

## 界面

- 使用居中阅读栏、清晰字级和细分隔线，不添加卡片、阴影、装饰动画或无关介绍。
- 浅色为白底深灰文字，深色跟随系统偏好；键盘焦点必须可见。
- 移动端保持三项联系方式完整可读，邮箱允许换行。
- 自托管字体来源与许可证见 `docs/public/fonts/README.md`。

## 技术与发布

使用 VitePress。源码分支为 `source`，GitHub Actions 测试并构建后通过 Pages artifact 部署，同时替换 `main` 的生成文件镜像。

修改后运行 `npm test`、`npm run docs:check` 和 `npm run docs:build`，并在浏览器检查桌面、移动端、深色模式和三个真实联系链接。构建产物不得包含 `drafts` 或其他私有内容。
