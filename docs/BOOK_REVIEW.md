# LLM 全书进阶审校记录

2026 年 12 月 20 日。从提交 `8283eb7ca` 的五卷 443 节出发，修订原有 73 节，新增 7 章 29 节。全部 15 篇在[目录](https://xhongduo-tech.github.io/book/)的「进阶选读」中各有一个入口。新章直接接在相关主题之后，旧节网址与知识点锚点顺序保留。[逐节索引](BOOK_PROGRESS.md)列出大纲覆盖。

## 审阅结论

原稿已有分布式训练实验、模型对照和原始记录。主要空缺出现在从个例走到一般结论的那一步。例如，训练价目表没有给出需求变化时的决策边界，解码速度曲线没有区分估计的草稿收益与真实交付量，评测表也容易让读者把同一模板的重复作答当成独立试题。

本轮为每篇选了一项能推翻直觉的检验。前一列说明想验证什么，后一列说明读完能独立做什么。链接直接到正文，带有原始数据的实验另列复算入口。

| 篇 | 需要检查的判断 | 进阶内容与可核验结果 |
|---|---|---|
| 1 | 最大权重最值得保留吗 | [低秩压缩](https://xhongduo-tech.github.io/book/1-8/s2/)推导输入加权的最优近似，定位结论反转的 10% 边界 |
| 2 | 每行再补一格总能减少冲突吗 | [地址实验](https://xhongduo-tech.github.io/book/2-7/s2/#stride-banks)由最大公约数求重复数，区分标量访问与广播 |
| 3 | 两边都取平均等价于全局平均吗 | [双进程梯度实验](https://xhongduo-tech.github.io/book/3-6/s1/#lab-ddp)重现方向反转，覆盖没有有效标签的批次。[记录](experiments/3-6/ddp.json) |
| 4 | 标准分词的概率是文本概率吗 | [生成路径](https://xhongduo-tech.github.io/book/4-4/s1/#lab-paths)枚举两字符及结束符的不同路径，找到候选排名反转。[记录](experiments/4-4/paths.json) |
| 5 | 稀疏读取只要命中关键词就足够吗 | [近似误差与记忆](https://xhongduo-tech.github.io/book/5-11/s1/)从漏掉的概率质量推导输出界，换同分规则和距离做消融。[记录](experiments/5-11/) |
| 6 | 总需求相同就采用相同的训练配比吗 | [按入口拆分](https://xhongduo-tech.github.io/book/6-3/s4/#mixture-control)，再按[重复率](https://xhongduo-tech.github.io/book/6-4/s3/#risk-control)核对真实独立信息量。[复算](../tools/risk_book_6_4.py) |
| 7 | 设备数相同就有相同通信代价吗 | [服务器架构](https://xhongduo-tech.github.io/book/7-11/s1/)对照华为和英伟达的机内与跨域路径，构造总流量相同而最慢入口相差八倍的例子 |
| 8 | 奖励上升就说明策略更好了吗 | [策略更新](https://xhongduo-tech.github.io/book/8-13/s1/)用精确梯度和多种子试验拆分偏差、判分漏洞与旧样本误差。[记录](experiments/8-13/) |
| 9 | 上游图表纵轴是否等于在线实收速度 | [DeepInfer](https://xhongduo-tech.github.io/book/9-11/s1/)区分离线引擎与生产服务，重放固定版本绘图函数并验证变长模式的反例。[记录](experiments/9-11/) |
| 10 | 统一校准的覆盖能代表每个分组吗 | [检索校准](https://xhongduo-tech.github.io/book/10-15/s1/)改变措辞与分组后分别计算命中、拒答和候选数量。[记录](experiments/10-15/) |
| 11 | 保留的位置越多越能读清楚吗 | [视觉压缩](https://xhongduo-tech.github.io/book/11-10/s1/#n06)枚举墨点碰撞，配合[文档扰动](experiments/11-9/)分辨坐标与文字层问题 |
| 12 | 领先就停还能控制误报吗 | [序贯评测](https://xhongduo-tech.github.io/book/12-7/s3/)枚举首次越界的概率，对照固定检验和非负超鞅。[复算](../tools/monitor_book_12_7.py) |
| 13 | 回填失败一定是干预太弱吗 | [交互效应](https://xhongduo-tech.github.io/book/13-4/s2/#causal-contrast)分离原本的分数劣势和修补增量。[复算](../tools/contrast_book_13_14.py) |
| 14 | 路由到最好的方法能多答对多少 | [选择上限](https://xhongduo-tech.github.io/book/14-3/s2/#oracle-budget)按种子和题号配对，量出错误派单的代价。[原始答卷](experiments/14-3/budget.json) |
| 15 | 单店 99% 按时能保证总店准时吗 | [并发长尾](https://xhongduo-tech.github.io/book/15-2/s2/#fanout)比较独立、完全同步和未知相关三种情形 |

## 验证口径

- 用 `python tools/audit_manuscript.py` 检查题录、首节引言、练习反馈、从每节到下一节的链接、代码环境和输出配对。用 `python tools/build.py` 再查锚点、站内链接与索引。结构检查只能证明读者可以找到材料。
- 在 Python 3.12 环境用 `python tools/verify_notes.py` 实际执行带输出的示例。全书 780 段 Python，另有书外文章与项目。多进程、模型训练和源数据复算按相应实验目录运行。重点实验另做独立复跑。
- 对照论文、论文附录、模型配置、厂商规格和源码，区分假设、作者报告、模拟与本地实测。审查覆盖五卷结构，并按风险选取旧稿核实，未重新执行全部历史训练或逐句复核所有引文。外部链接可达性检测不能代替事实审查，部分站点会限流或阻止自动请求。
- 服务器吞吐、硬件采购和商用模型不能从小规模 CPU 实验外推。DeepInfer 复算的是上游绘图逻辑，未在昇腾与 NVIDIA 整机部署。分组检索、注意力、强化学习和版面实验均保留了数据范围与反例。生产结论需要同批真实负载、同等服务目标和设备端记录。
