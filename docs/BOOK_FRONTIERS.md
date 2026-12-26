# 《LLM 全书》进阶实验索引

2026 年 12 月 26 日。每个实验从一个可以推翻的判断开始，读者可以单独运行随文 Python 3.12 程序，改变一个条件再核对。下表链接到书中对应实验。相关章节的核验日期指本次复核的新内容。

| 章节和问题 | 复查时应保留的证据 |
| --- | --- |
| [7.7.3 后台存档为什么拖慢下一次同步](https://xhongduo-tech.github.io/book/7-7/s3/#overlap) | 对照不存档、共用上行、分开上行的梯度完成时间、写入尾部和总步时。 |
| [7.9.3 四个进程只回来两个，下一张单从哪里接](https://xhongduo-tech.github.io/book/7-9/s3/#replay) | 原始样本顺序、已提交步、预读位置、分片状态、进程数量和有效恢复时间。 |
| [7.11.5 四张卡还亮着，能否凑出一份完整模型](https://xhongduo-tech.github.io/book/7-11/s5/#quorum) | 完整副本组数、更新参与者、全局批量、局部失败与故障域。 |
| [9.10.2 只能留下两份状态，该删掉最老的那份吗](https://xhongduo-tech.github.io/book/9-10/s2/#fork-point) | 完整层连续块、状态快照和下一轮分支分布，以及不同保留策略的重算量。 |
| [10.13.5 为什么第五步越来越稳，整单却越来越难交](https://xhongduo-tech.github.io/book/10-13/s5/#first-failure) | 每条业务链首次不可恢复错误出现的位置、仍有机会完成的任务数和超时任务。 |
| [11.6.3 断线重连以后，十三本的「本」还在吗](https://xhongduo-tech.github.io/book/11-6/s3/#audio-replay) | 首个听得见的样本、打断后的播放量、静音、重连分片和缺失的尾音。 |
| [11.7.1 一帧拍到了，回答时能用上吗](https://xhongduo-tech.github.io/book/11-7/s1/#frame-arrival) | 原始采集时刻、到达时刻、可说话窗口，以及错答、迟答和静默的数量。 |
| [11.10.2 新一轮声音变慢，为什么监控曲线还很平](https://xhongduo-tech.github.io/book/11-10/s2/#jitter) | 按同一接收流分段核算抖动缓冲，区分累计量、区间量与用户听到的时刻。 |
| [12.6.4 助手退步了，还是评委换了把尺子](https://xhongduo-tech.github.io/book/12-6/s4/#judge-drift) | 两版助手与两版评委交叉判分、固定人工参考、每题三次、误放和误拒。 |
| [12.7.2 多对四次，这份改善能带到下个月吗](https://xhongduo-tech.github.io/book/12-7/s2/#paired-orders) | 按订单配对的重抽区间、独立单位、缺失尝试和人工复核版本。 |
| [15.1.2 两类请求都进步，总分为什么降了](https://xhongduo-tech.github.io/book/15-1/s2/#traffic-mix) | 按任务类别分开的版本成绩、流量权重和固定旧流量后的反事实总分。 |

## 复验范围

以上 11 段新增程序只依赖 Python 标准库。正文附带的输出由程序直接生成，可用下列命令同时比对这 11 节的全部 27 段示例。

```sh
python tools/verify_notes.py content/book/7-7/3.md content/book/7-9/3.md content/book/7-11/5.md content/book/9-10/2.md content/book/10-13/5.md content/book/11-6/3.md content/book/11-7/1.md content/book/11-10/2.md content/book/12-6/4.md content/book/12-7/2.md content/book/15-1/2.md
```

新程序演算的是设定输入下的排程、回放和统计结果。跨节点停机、在线语音、实际流量与人工复核数据仍需按现场条件另测。更新上游版本时，请同时核对正文链接、章级来源和相应的实验假设。
