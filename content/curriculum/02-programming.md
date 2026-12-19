---
part: 2
title: 编程与计算机系统基础
subtitle: Python、NumPy、PyTorch、GPU 与系统知识 —— 之后每一章的代码都建立在这里
---
## 2.1 Python 核心与进阶 {pace=9}
> goal: 用三行搜索日志学会 Python 的名字、容器、函数、对象和迭代，定位计数翻倍、漏读与并列顺序错误。
> lab: 写一个带类型标注的词频命令，比较两种计数算法，用十三项测试验收，再构建 wheel 并装进另一套环境。
> verified: 2026-12-19
> src: [Python 教程](https://docs.python.org/zh-cn/3.12/tutorial/index.html) · [Python 速览](https://docs.python.org/zh-cn/3.12/tutorial/introduction.html) · [流程控制](https://docs.python.org/zh-cn/3.12/tutorial/controlflow.html) · [数据结构](https://docs.python.org/zh-cn/3.12/tutorial/datastructures.html) · [数据模型](https://docs.python.org/zh-cn/3.12/reference/datamodel.html) · [计数、并列顺序与合并](https://docs.python.org/3.12/library/collections.html#collections.Counter.most_common) · [数据类](https://docs.python.org/zh-cn/3.12/library/dataclasses.html) · [attrs](https://www.attrs.org/en/stable/overview.html) · [Pydantic 模型](https://docs.pydantic.dev/latest/concepts/models/) · [协议和类型](https://docs.python.org/zh-cn/3.12/library/typing.html) · [迭代器](https://docs.python.org/zh-cn/3.12/library/itertools.html) · [缓存与包装](https://docs.python.org/zh-cn/3.12/library/functools.html) · [异步任务](https://docs.python.org/zh-cn/3.12/library/asyncio-task.html) · [线程与进程池](https://docs.python.org/zh-cn/3.12/library/concurrent.futures.html) · [计时](https://docs.python.org/zh-cn/3.12/library/timeit.html) · [剖析](https://docs.python.org/zh-cn/3.12/library/profile.html) · [line_profiler 逐行计时](https://kernprof.readthedocs.io/en/latest/) · [内存跟踪](https://docs.python.org/zh-cn/3.12/library/tracemalloc.html) · [Memray 内存分析](https://bloomberg.github.io/memray/) · [日志](https://docs.python.org/zh-cn/3.12/library/logging.html) · [命令行](https://docs.python.org/zh-cn/3.12/library/argparse.html) · [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) · [pickle 边界](https://docs.python.org/zh-cn/3.12/library/pickle.html) · [Arrow 列式格式](https://arrow.apache.org/docs/format/Columnar.html) · [自由线程构建](https://docs.python.org/3/howto/free-threading-python.html) · [进程启动方式](https://docs.python.org/3/library/multiprocessing.html) · [Python 3.15 变化](https://docs.python.org/3.15/whatsnew/3.15.html) · [PEP 8](https://peps.python.org/pep-0008/) · [Python 打包](https://packaging.python.org/en/latest/tutorials/packaging-projects/) · [pytest 参数化](https://docs.pytest.org/en/stable/how-to/parametrize.html) · [mypy](https://mypy.readthedocs.io/en/stable/getting_started.html) · [Ruff](https://docs.astral.sh/ruff/tutorial/) · [词频工具和计时记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/2-1)
### 七个词，谁排第二
- 变量、对象与引用语义
- 数值、字符串、布尔与 None
- 列表、元组、字典、集合及其复杂度
- 切片与索引的细节
- 条件、循环、推导式与生成器表达式
- 函数：参数默认值陷阱、*args / **kwargs、关键字限定参数
- 作用域与闭包：LEGB 规则
- 异常处理：try / except / finally 与自定义异常
- 上下文管理器与 with 语句
- 模块与包：import 机制、__init__.py、相对导入
- 文件 I/O、pathlib 与编码（UTF-8）
- 字符串格式化：f-string 与格式规范
### 早晚班为什么会共用一本账
- 类、实例、类属性与实例属性
- 继承、多重继承与 MRO
- 特殊方法：__init__ / __repr__ / __getitem__ / __call__ 等
- 属性：property 与描述符
- dataclass 与 attrs / pydantic 的角色
- 抽象基类 abc 与 Protocol 结构化类型
- 枚举 Enum
- __slots__ 与内存
### 一个文件，第二次为什么读不到
- 迭代器协议与可迭代对象
- 生成器、yield 与惰性求值
- 装饰器：原理与带参装饰器
- functools：partial、lru_cache、wraps
- itertools：chain、islice、groupby、product
- 类型注解：typing、泛型、TypeVar、Literal、Optional
- 运行时类型检查与 mypy 静态检查
- 元类与 __init_subclass__（了解）
- 魔法：__getattr__、动态属性、monkey patch 的风险
- 反射：inspect、getattr、hasattr
### 八千个词，时间都花在哪一行
- 时间与空间复杂度的 Python 实测：timeit、cProfile、line_profiler
- GIL 的含义与影响
- 多线程、多进程与 asyncio 的选择
- asyncio：事件循环、协程、await、gather ~15
- concurrent.futures 与 multiprocessing
- 内存管理：引用计数与垃圾回收
- 内存分析：tracemalloc、memray
- Cython / numba / C 扩展的定位
- 序列化：pickle、json、msgpack、Arrow
### 从一段函数到一条可安装的命令
- 项目结构与 pyproject.toml
- 单元测试：pytest、fixture、parametrize
- 日志：logging 配置与结构化日志
- 命令行：argparse / click / typer
- 配置：环境变量、dotenv、pydantic-settings
- 文档字符串与类型注解约定
- 代码风格：PEP 8 与 ruff
- 打包与发布（wheel、PyPI）基础

## 2.2 Linux、Shell 与系统基础 {pace=10}
> goal: 追踪词频作业从启动、读入到发布的每一步，分清进程占用、整机余量、输入等待和过期报告。
> lab: 在两颗逻辑 CPU 的隔离 Linux 虚拟机中制造短时单核负载，对照 top、iostat、ss 和计时结果。验证坏输入不会覆盖完整日报。另列远端与 GPU 复查方法。
> verified: 2026-12-19
> src: [Linux目录](https://man7.org/linux/man-pages/man7/hier.7.html) · [umask](https://man7.org/linux/man-pages/man2/umask.2.html) · [top](https://man7.org/linux/man-pages/man1/top.1.html) · [ps](https://man7.org/linux/man-pages/man1/ps.1.html) · [信号](https://man7.org/linux/man-pages/man7/signal.7.html) · [ss](https://man7.org/linux/man-pages/man8/ss.8.html) · [iostat](https://man7.org/linux/man-pages/man1/iostat.1.html) · [cron](https://man7.org/linux/man-pages/man5/crontab.5.html) · [journalctl](https://man7.org/linux/man-pages/man1/journalctl.1.html) · [systemd](https://man7.org/linux/man-pages/man5/systemd.service.5.html) · [Bash](https://www.gnu.org/software/bash/manual/bash.html) · [chmod](https://man7.org/linux/man-pages/man1/chmod.1.html) · [jq](https://jqlang.org/manual/) · [Make](https://www.gnu.org/software/make/manual/make.html) · [xargs并发](https://man7.org/linux/man-pages/man1/xargs.1.html) · [just](https://just.systems/man/en/) · [NVIDIA拓扑](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [内存概念](https://docs.kernel.org/admin-guide/mm/concepts.html) · [大页](https://docs.kernel.org/admin-guide/mm/transhuge.html) · [cgroupv2](https://docs.kernel.org/admin-guide/cgroup-v2.html) · [命名空间](https://man7.org/linux/man-pages/man7/namespaces.7.html) · [epoll](https://man7.org/linux/man-pages/man7/epoll.7.html) · [mmap](https://man7.org/linux/man-pages/man2/mmap.2.html) · [NUMA](https://man7.org/linux/man-pages/man7/numa.7.html) · [亲和性](https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html) · [malloc](https://man7.org/linux/man-pages/man3/malloc.3.html) · [lscpu](https://man7.org/linux/man-pages/man1/lscpu.1.html) · [内存策略](https://www.kernel.org/doc/html/latest/admin-guide/mm/numa_memory_policy.html) · [JuiceFS](https://juicefs.com/docs/community/architecture/) · [CUDA最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [PyTorch数据加载](https://docs.pytorch.org/docs/main/data.html) · [Lustre](https://www.lustre.org/about/) · [IBM存储](https://www.ibm.com/products/storage-scale) · [虚拟机实测](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/2-2)
### 命令没找到，处理器却很忙
- 文件系统层级：/ /usr /etc /var /proc /dev
- 权限模型：用户、组、chmod、chown、umask
- 进程管理：ps、top / htop、kill、信号
- 前后台作业：&、nohup、jobs、systemd 服务
- 软件安装：apt / yum / 源码编译
- 环境变量与 PATH、shell 启动文件
- 定时任务：cron
- 日志：journalctl、/var/log
- 压缩与归档：tar、gzip、zstd
### 别让坏输入清空昨天的日报
- 变量、引号与展开
- 条件、循环与函数
- 退出码与 set -euo pipefail
- 管道、here-doc、进程替换
- 文本三剑客：grep / sed / awk
- jq 处理 JSON
- 脚本里的并行：xargs -P、GNU parallel
- Makefile 与 just：任务编排
### 一条管道怎样把两道工序接起来
- 进程与线程
- 虚拟内存、页表与缺页
- 页缓存与 mmap
- 内存分配：malloc、碎片、OOM Killer
- 文件描述符与 I/O 模型：阻塞、非阻塞、多路复用（epoll）
- 系统调用与用户态 / 内核态
- 调度器与 CPU 亲和性
- NUMA 架构与跨 socket 访问代价
- 大页（HugePages）
- 容器基础：cgroups 与 namespace
### 从缓存行到整台机器，哪一步拖慢了交付
- CPU 缓存层级：L1 / L2 / L3 与缓存行
- 内存带宽与延迟
- SSD / NVMe / 分布式文件系统（Lustre、GPFS、JuiceFS）
- 数据加载的 I/O 瓶颈
- PCIe 带宽与拓扑
- 机器拓扑查看：lscpu、numactl、nvidia-smi topo

## 2.3 网络与分布式系统基础 {pace=10}
> goal: 用一份日报跟踪第一行何时可读、重复提交是否多记，以及作业要等多久才能交付。
> lab: 在回环地址运行 FastAPI 和 curl，分别测 21 次完整数组与 SSE，再用 wrk 比较一条和八条连接。用 SQLite 重放断线后的请求，最后给三份作业排班。
> verified: 2026-12-19
> src: [OSI 七层参考模型](https://www.itu.int/rec/T-REC-X.200/en) · [互联网主机的分层方式](https://www.rfc-editor.org/rfc/rfc1122) · [DNS](https://www.rfc-editor.org/rfc/rfc1034) · [TCP](https://www.rfc-editor.org/rfc/rfc9293) · [拥塞控制](https://www.rfc-editor.org/rfc/rfc5681) · [QUIC](https://www.rfc-editor.org/rfc/rfc9000) · [HTTP 语义](https://www.rfc-editor.org/rfc/rfc9110) · [HTTP/1.1](https://www.rfc-editor.org/rfc/rfc9112) · [HTTP/2](https://www.rfc-editor.org/rfc/rfc9113) · [HTTP/3](https://datatracker.ietf.org/doc/html/rfc9114) · [TLS 1.3 标准](https://www.rfc-editor.org/rfc/rfc8446) · [REST 的资源思路](https://ics.uci.edu/~fielding/pubs/dissertation/rest_arch_style.htm) · [Server-Sent Events，简称 SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html) · [WebSocket](https://www.rfc-editor.org/rfc/rfc6455) · [FastAPI 的 SSE 接口](https://fastapi.tiangolo.com/tutorial/server-sent-events/) · [首字节计时](https://curl.se/docs/manpage.html#time_starttransfer) · [wrk](https://github.com/wg/wrk/tree/4.2.0) · [原始记录和复测方法](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/2-3) · [gRPC](https://grpc.io/docs/what-is-grpc/core-concepts/) · [Protobuf](https://protobuf.dev/programming-guides/proto3/) · [负载均衡](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/overview) · [Nginx 文档](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering) · [TCP 窗口扩展](https://www.rfc-editor.org/rfc/rfc7323) · [RoCE](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-43/Network-Solutions/RDMA-over-Converged-Ethernet-RoCE/) · [八项错误假设](https://blog.apnic.net/2025/12/08/21-years-and-counting-of-eight-fallacies-of-distributed-computing/) · [CAP 原论文](https://users.ece.cmu.edu/~adrian/731-sp04/readings/GL-cap.pdf) · [Raft](https://raft.github.io/raft.pdf) · [Paxos](https://lamport.azurewebsites.net/pubs/paxos-simple.pdf) · [失效租约](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html) · [Kafka](https://kafka.apache.org/42/design/design/) · [RabbitMQ](https://www.rabbitmq.com/docs/confirms) · [Redis Streamss](https://redis.io/docs/latest/develop/data-types/streams/) · [缓存](https://aws.amazon.com/builders-library/caching-challenges-and-strategies/) · [约束](https://www.postgresql.org/docs/current/ddl-constraints.html) · [S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) · [幂等](https://docs.aws.amazon.com/wellarchitected/2024-06-27/framework/rel_prevent_interaction_failure_idempotent.html) · [重试](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) · [过载](https://sre.google/sre-book/handling-overload/) · [OpenTelemetry](https://opentelemetry.io/docs/concepts/signals/) · [熔断](https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker) · [SQLite UPSERT](https://www.sqlite.org/lang_upsert.html) · [SQLite 事务](https://www.sqlite.org/lang_transaction.html) · [sbatch](https://slurm.schedmd.com/sbatch.html) · [调度和优先级](https://slurm.schedmd.com/priority_multifactor.html) · [Kubernetes 工作负载](https://kubernetes.io/docs/concepts/workloads/) · [Service](https://kubernetes.io/docs/concepts/services-networking/service/) · [Job](https://kubernetes.io/docs/concepts/workloads/controllers/job/) · [设备插件](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Ray Core](https://docs.ray.io/en/latest/ray-core/key-concepts.html) · [任务容错](https://docs.ray.io/en/latest/ray-core/fault_tolerance/tasks.html) · [抢占](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) · [配额](https://kubernetes.io/docs/concepts/policy/resource-quotas/) · [GitHub Actions](https://docs.github.com/en/actions/get-started/understand-github-actions) · [动态资源分配](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/) · [Kubernetes 1.38](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/)
### 响应头到了，第一行还要等多久
- OSI 与 TCP/IP 分层
- IP、端口、DNS
- TCP：三次握手、拥塞控制、重传
- UDP 与 QUIC
- HTTP/1.1、HTTP/2、HTTP/3
- HTTPS 与 TLS 基础
- RESTful API 设计
- WebSocket 与 Server-Sent Events（流式输出的基础）
- gRPC 与 Protobuf
- 反向代理与负载均衡：Nginx、Envoy
- 网络延迟、带宽与 BDP
- RDMA、InfiniBand 与 RoCE（预览）
### 断线后再交一次，会记成四十条吗
- 分布式系统的八大谬误
- CAP 与一致性模型
- 共识：Paxos / Raft 直觉
- 分布式锁与租约
- 消息队列：Kafka、RabbitMQ、Redis Streams
- 缓存：Redis、缓存穿透 / 击穿 / 雪崩
- 数据库：关系型、KV、文档、列式
- 对象存储：S3 语义
- 幂等性、重试与超时
- 限流、熔断与降级
- 可观测性：日志、指标、追踪（OpenTelemetry）
### 一百家店都要日报，谁先拿到
- Slurm：作业提交、分区、资源请求
- Kubernetes 核心对象：Pod、Deployment、Service、Job
- GPU 调度与设备插件
- Ray：任务、Actor 与分布式并行 ~15
- 作业队列、抢占与优先级
- 多租户与配额
- CI/CD 基础：GitHub Actions

## 2.4 数据结构与算法（面向 LLM 工程） {pace=10}
> goal: 从查询、改期与去重判断怎样保存数据，能推演堆更新和相邻符号合并，比较时间、空间和输出是否一致。
> lab: 用全扫描与带词形索引的堆在同一份 100 MB 合成清单上训练 96 轮 BPE，比较时间、替换次数与每轮规则，说明结论能否推广。
> verified: 2026-12-19
> src: [基础数据结构](https://opendatastructures.org/ods-python/) · [堆与优先队列](https://docs.python.org/3/library/heapq.html) · [双端队列](https://docs.python.org/3/library/collections.html#collections.deque) · [二分定位](https://docs.python.org/3/library/bisect.html) · [MIT 算法课](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/pages/lecture-notes/) · [相似检索与去重](https://docs.snowflake.com/en/user-guide/querying-approximate-similarity) · [HNSW](https://arxiv.org/abs/1603.09320) · [BPE](https://aclanthology.org/P16-1162/) · [BPE 训练实现](https://huggingface.co/blog/tokenizers-v1-release) · [别名法](https://www.keithschwarz.com/darts-dice-coins/) · [字符串算法](https://cp-algorithms.com/string/prefix-function.html) · [多模式匹配](https://cp-algorithms.com/string/aho_corasick.html) · [水塘抽样](https://www.cs.umd.edu/~samir/498/vitter.pdf) · [维特比解码](https://web.stanford.edu/~jurafsky/slp3/A.pdf) · [布隆过滤器](https://redis.io/docs/latest/develop/data-types/probabilistic/bloom-filter/) · [后缀数组](https://cp-algorithms.com/string/suffix-array.html) · [全扫描与索引脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_2_4.py) · [实测与合并记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/2-4)
### 同一张待办表，查询和改期各要找几次
- 数组、链表、栈、队列、双端队列
- 哈希表与冲突处理
- 堆与优先队列
- 平衡树、跳表
- Trie（前缀树）与其在分词和约束解码中的应用 ~15
- 图的表示：邻接表 / 邻接矩阵
- 并查集
- 布隆过滤器与 MinHash（去重用） ~15
- 位图与位运算技巧
### 一千万个书号，每次都要重新数吗
- 大 O 分析与均摊分析
- 排序：快排、归并、堆排序与 top-k 选择
- 二分查找与应用
- 双指针与滑动窗口
- 动态规划：背包、编辑距离、Viterbi ~15
- 贪心与分治
- 图遍历：BFS / DFS、拓扑排序
- 最短路：Dijkstra
- 字符串匹配：KMP、Aho–Corasick、后缀数组 ~15
- 近似最近邻：LSH、HNSW 的算法直觉 ~20
- 局部敏感哈希与相似性搜索
- 采样算法：水塘抽样、别名法（alias method）
- 内存局部性与缓存友好的算法设计

## 2.5 NumPy 与科学计算 {pace=9}
> goal: 用三家店的坐标读懂数组的轴、共享内存和广播，检查向量化代码的数值与数据质量。
> lab: 用 NumPy 实现 k-means 与线性回归。同初值计时，复核分组和回归系数，用单精度反例检验公式改写。
> verified: 2026-12-19
> src: [数组和内存](https://numpy.org/doc/stable/reference/arrays.ndarray.html) · [数值类型](https://numpy.org/doc/stable/user/basics.types.html) · [创建数组](https://numpy.org/doc/stable/user/basics.creation.html) · [索引规则](https://numpy.org/doc/stable/user/basics.indexing.html) · [视图与副本](https://numpy.org/doc/stable/user/basics.copies.html) · [形状和拼接](https://numpy.org/doc/stable/reference/routines.array-manipulation.html) · [广播](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [通用函数](https://numpy.org/doc/stable/reference/ufuncs.html) · [沿轴求和](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) · [矩阵乘法](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) · [dot](https://numpy.org/doc/stable/reference/generated/numpy.dot.html) · [einsum](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) · [线性代数](https://numpy.org/doc/stable/reference/routines.linalg.html) · [最小二乘](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) · [Generator](https://numpy.org/doc/stable/reference/random/generator.html) · [排序与选择](https://numpy.org/doc/stable/reference/routines.sort.html) · [精度与舍入](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html) · [内存映射](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) · [pandas 合并](https://pandas.pydata.org/docs/user_guide/merging.html) · [缺失值](https://pandas.pydata.org/docs/user_guide/missing_data.html) · [分组](https://pandas.pydata.org/docs/user_guide/groupby.html) · [Arrow 与 Parquet](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_table.html) · [Matplotlib](https://matplotlib.org/stable/users/explain/quick_start.html) · [热力图](https://seaborn.pydata.org/generated/seaborn.heatmap.html) · [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [防止泄漏](https://scikit-learn.org/stable/common_pitfalls.html) · [Polars](https://docs.pola.rs/user-guide/lazy/using/) · [DuckDB](https://duckdb.org/docs/stable/data/parquet/overview) · [Dask](https://docs.dask.org/en/stable/dataframe-best-practices.html) · [分组计数](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html)
### 三家店选两个仓，怎么读数组的轴
- ndarray 的内存布局：连续、步长（strides）、行主序 / 列主序
- dtype 与类型转换
- 创建数组：zeros、arange、linspace、random
- 索引：基本、布尔、花式索引
- 视图（view）与副本（copy）
- reshape、transpose、swapaxes、squeeze / unsqueeze
- 拼接与拆分：concatenate、stack、split
- 广播规则逐步推演 ~12
- 通用函数 ufunc 与向量化
- 归约操作与 axis 参数、keepdims
### 把仓库搬到哪里，怎样同时算得快又算得准
- np.dot / matmul / @ 的区别
- einsum：写出任意张量收缩 ~15
- np.linalg：solve、inv、eig、svd、qr
- 随机数：Generator、种子与可复现
- 排序、argsort、argmax、partition
- 原地操作与内存节省
- 数值精度：float32 与 float64 的取舍
### 一笔运费为何多算了一次
- pandas：Series、DataFrame、groupby、merge
- 缺失值与类型处理
- Parquet / Arrow 与大数据文件
- matplotlib / seaborn 基础绘图
- 画训练曲线、热力图、嵌入降维图
- scikit-learn 的 API 约定：fit / predict / transform
- 大数据：Polars、DuckDB、Dask 简介
- 内存映射：np.memmap

## 2.6 PyTorch 核心 {pace=11}
> goal: 从一条梯度路径写到完整分类器，能独立检查参数更新、输入掩码、设备和计时范围。
> lab: 只用张量和自动求导手写两层 MLP，在 MNIST 测试集答对 9,822/10,000。用 CPU 追踪分桶开销，在 SmolLM2 上对照合批与单句结果。
> verified: 2026-12-19
> src: [autograd](https://docs.pytorch.org/docs/2.16/notes/autograd.html) · [func](https://docs.pytorch.org/docs/2.16/func.html) · [checkpoint](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html) · [tensor_view](https://docs.pytorch.org/docs/2.16/tensor_view.html) · [nn](https://docs.pytorch.org/docs/2.16/nn.html) · [nn.init](https://docs.pytorch.org/docs/2.16/nn.init.html) · [optim](https://docs.pytorch.org/docs/2.16/optim.html) · [amp](https://docs.pytorch.org/docs/2.16/amp.html) · [data](https://docs.pytorch.org/docs/2.16/utils/data.html) · [torch.compile](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) · [profiler](https://docs.pytorch.org/docs/2.16/profiler.html) · [cuda](https://docs.pytorch.org/docs/2.16/notes/cuda.html) · [randomness](https://docs.pytorch.org/docs/2.16/notes/randomness.html) · [library](https://docs.pytorch.org/docs/2.16/library.html) · [jit](https://docs.pytorch.org/docs/stable/jit.html) · [onnx](https://docs.pytorch.org/docs/2.16/onnx.html) · [torch.autograd.gradcheck](https://docs.pytorch.org/docs/2.16/notes/gradcheck.html) · [自定义算子](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) · [MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) · [Auto 类](https://huggingface.co/docs/transformers/model_doc/auto) · [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) · [流式数据](https://huggingface.co/docs/datasets/stream) · [Accelerate](https://huggingface.co/docs/accelerate/basic_tutorials/launch) · [Safetensors](https://huggingface.co/docs/safetensors/index) · [Lightning](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html) · [JAX](https://docs.jax.dev/en/latest/quickstart.html) · [pmap 迁移](https://docs.jax.dev/en/latest/migrate_pmap.html) · [自动微分](https://docs.pytorch.org/docs/2.16/autograd.html) · [序列化](https://docs.pytorch.org/docs/2.16/notes/serialization.html) · [导出](https://docs.pytorch.org/docs/2.16/export.html) · [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [编译教程](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [自定义求导](https://docs.pytorch.org/docs/2.16/notes/extending.html) · [激活内存](https://docs.pytorch.org/docs/2.16/torch_cuda_memory.html) · [模块钩子](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html)
### 一个像素出错，梯度怎么找到旋钮
- Tensor 的创建、dtype、device
- 与 NumPy 互转与内存共享
- 张量运算与原地操作的陷阱
- requires_grad、计算图与 grad_fn
- backward()：梯度累积与清零
- torch.no_grad / inference_mode
- detach 与梯度截断
- 自定义 autograd.Function ~15
- 高阶导数与 torch.func（grad、vmap、jacrev）
- hook：forward / backward hook
- 梯度检查点 torch.utils.checkpoint
- 张量的存储：storage、stride、contiguous
### 从四张参数表到一万张独立试卷
- nn.Module：参数、缓冲区、子模块注册
- 常用层：Linear、Embedding、Conv、LayerNorm、Dropout
- 初始化：nn.init 与默认初始化
- state_dict 与模型保存加载
- 损失函数：CrossEntropyLoss、BCEWithLogits、MSE
- 优化器与学习率调度器
- 训练循环的标准结构与常见错误
- train() / eval() 与 Dropout、BN 行为差异
- 梯度裁剪与梯度累积的实现
- 混合精度：autocast 与 GradScaler ~15
- Dataset、DataLoader、collate_fn 与多进程加载
- 动态 padding 与按长度分桶
### 少算三分之一，时间省在哪里
- torch.compile 的基本使用与限制 ~15
- profiler：torch.profiler 与 chrome trace
- 内存分析：memory_summary、snapshot、OOM 排查 ~15
- 异步执行与 cuda.synchronize
- pin_memory 与数据传输重叠
- 可复现性：确定性算子
- 自定义算子：C++/CUDA extension、torch.library
- TorchScript、ONNX 与导出
- 单元测试 PyTorch 代码：梯度检验与形状断言
- 常见 bug 清单：shape 错位、广播误用、忘记 eval()、数据泄漏
### 同一句话合批后，为什么读出了不同的向量
- Hugging Face Transformers 的 API：AutoModel / AutoTokenizer
- Datasets 与 streaming
- Accelerate 与 Trainer
- safetensors 格式与为何优于 pickle
- PyTorch Lightning 与 JAX 的对比定位
- JAX 基础：jit、grad、vmap、pmap（了解）

## 2.7 GPU 与 CUDA 入门 {pace=12}
> goal: 给一千份答卷分工，按访存和算力估算耗时，能定位漏算、屏障和补位错误。
> lab: 写出 Triton 加法与融合 softmax，实跑解释器并离线编译。另附 CUDA 环境对比 PyTorch 有效带宽的脚本和可复算示例。
> verified: 2026-12-20
> src: [调试与解释器](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) · [向量加法](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) · [融合 softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) · [编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [性能分析](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [V100](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100 至 B200](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) · [TPU 阵列](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) · [昇腾算子](https://github.com/Ascend/samples) · [寒武纪 CNNL](https://github.com/Cambricon/mlu-ops) · [SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) · [CUTLASS](https://docs.nvidia.com/cutlass/latest/overview.html) · [CuTe](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) · [CUDA 数学库](https://docs.nvidia.com/cuda/cublas/index.html) · [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/latest/) · [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/) · [TileLang](https://github.com/tile-ai/tilelang) · [ThunderKittens](https://github.com/HazyResearch/ThunderKittens) · [矩阵乘法与算术强度](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
### 一千份试卷怎样排进 GPU
- CPU 与 GPU 设计哲学：延迟优化 vs 吞吐优化
- SM、warp、线程块、线程层级 ~15
- 内存层级：寄存器、共享内存、L2、HBM
- 内存带宽与算术强度：Roofline 模型 ~20
- Tensor Core 与矩阵乘加单元
- 主流 GPU：V100 / A100 / H100 / H200 / B200 与 AMD MI300 的对比
- 国产加速器：昇腾、寒武纪等的生态概览
- TPU 与 Systolic Array
- 显存容量规划：权重、梯度、优化器状态、激活
- nvidia-smi 与 DCGM 监控指标
### 写一段 CUDA，沿着数据检查每次等待
- 内核函数、grid / block 配置
- 线程索引计算与边界处理
- 全局内存合并访问
- 共享内存与 bank conflict
- 同步：__syncthreads 与原子操作
- 规约（reduction）的经典优化
- 矩阵乘法的分块优化路径 ~20
- Stream 与异步拷贝
- CUDA Graph
- Occupancy 与资源限制
- Nsight Systems / Nsight Compute 基础
### Triton 融合算子与带宽实验
- Triton：块编程模型 ~15
- CUTLASS 与 CuTe
- ThunderKittens / TileLang 等新兴 DSL（了解）
- 算子融合的收益与实现
- cuDNN、cuBLAS、cuBLASLt 与 NCCL 的角色
- ROCm 与 HIP 简介
