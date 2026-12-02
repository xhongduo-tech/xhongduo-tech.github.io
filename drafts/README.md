# 私有工作区

除本说明外，`drafts` 默认被 Git 忽略，不进入公开站点。研究提纲、项目任务、写作笔记和文章草稿在这里保留；文章完成核对后再移入 `docs/articles`，设置 `status: published` 并声明真实 `prerequisites`。

本仓库在 GitHub 上是公开的；不要通过强制添加文件把私有草稿提交到仓库，也不要把求职记录、单位内部资料、凭据或外部备份放在这里。

## 全年计划

本地 `year-plan.json` 是私有全年计划，结构为：

```json
{
  "startDate": "YYYY-MM-DD",
  "timeZone": "Asia/Shanghai",
  "weeks": [
    {
      "topic": "本周主题",
      "days": [
        { "tasks": [{ "title": "当天任务", "minutes": 60 }] }
      ]
    }
  ]
}
```

`weeks` 按连续七天组织。该文件仅供本地规划，不进入公开站点、浏览器数据或部署工作流；不要提交该 JSON，也不要为它配置公开 Todo 或远程 Secret。
