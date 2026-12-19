# 2.2 从计数进程到日报发布

## 复核 CPU 记录

在你管理的独立 Linux 练习环境中复制本目录和相邻的 `2-1` 目录，保留相对位置。需要 Bash、Python 3.12 或更新版本、procps-ng 的 ps 与 top、lscpu、ss、iostat 和 jq。脚本本身不需要管理权限，不依赖 2.1 的包安装。它会用一颗逻辑 CPU 反复计数约四秒，随后另测两种算法。请勿在多人共用的繁忙服务上运行。

```bash
bash docs/experiments/2-2/run.sh
```

2026 年 12 月 19 日，用 macOS 的 Virtualization 框架在本地启动 2 vCPU、1 GiB、无网卡和无数据盘的临时虚拟机。内核与根文件系统来自 [Alpine Linux 3.25.0 aarch64](https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/aarch64/)，仅在内存中运行。来宾系统使用 Python 3.14.11、Bash 5.3.9、procps-ng 4.0.7、iproute2 7.3.0、BusyBox iostat、util-linux lscpu 和 jq 1.8.2。临时根文件系统中以初始化账号运行，PID 每次可能不同。两种算法来自 [measure.py](../2-1/measure.py)。本次没有远程登录其他主机，也没有 GPU，未测 GPU 与主机互连速度或网络存储吞吐。

[linux.txt](linux.txt) 是本次虚拟机串口输出中 START 到 END 的部分，去掉了行尾空白，保留了期间的内核消息。第一屏可能包含启动期活动，重点比对第二屏进程行、第二段 iostat 和末尾进程自计时。末八行数组依次为词数、不同词数、计数法、五轮中位毫秒数和单独跟踪的峰值字节。四秒窗口的次数包含每轮核对结果的时间，和下方单独计时的口径不同。其他机器上的 CPU、任务号和时延不会完全相同。

## 检查日报脚本

先按 [2.1 的说明](../2-1/README.md) 安装 `book-count`，在同一环境下从仓库根目录执行以下命令。使用新建的临时工作区，测试结束自动清理。

```bash
bash docs/experiments/2-2/check.sh
```

三项测试分别验证中文带空格的路径、损坏输入保留旧文件、空输入发布空列表。实测在 macOS 运行安装后的命令，在上述 Linux 虚拟机里用指向同一源码的 `python3 -m book_count.cli` 启动器，均通过。虚拟机最初的 PATH 没包含启动器所在的 /usr/local/bin，补入该目录后复跑成功。

`report.sh` 适用于单个写入者和受控目录。若要自行测试，传入一个新的空输出目录，它会更新其中的 `report.json`。正式运行还需要独立批次标识、并发协调、失败告警和数据新鲜度检查。
