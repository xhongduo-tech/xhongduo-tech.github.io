# 2.3 同一份日报，两种返回方式

在本目录用 Python 3.12 创建独立环境。实验只在本机回环地址上运行。每份日报有三行，每行用异步等待模拟 40 毫秒的工作。普通接口在三行齐备后发回数组，事件流每次发送一行，另用一个 `done` 事件告知行数。两个接口均为只读，未加载模型。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn report:app --host 127.0.0.1 --port 18523 --no-access-log
```

保持服务运行，在同目录另一个终端依次执行。计时脚本使用 curl 8.7.1，压测使用 [wrk 4.2.0](https://github.com/wg/wrk/tree/4.2.0)，两者都要在命令搜索路径中。另建临时目录保存新结果，便于比较。完成后在第一个终端按 Ctrl+C 关闭服务。

```sh
curl -q --noproxy '*' -iNsS http://127.0.0.1:18523/report/events
here=$PWD
work=$(mktemp -d)
(cd "$work" && "$here/.venv/bin/python" "$here/probe.py")
for c in 1 8; do
  for path in report report/events; do
    wrk -t1 -c"$c" -d5s --latency "http://127.0.0.1:18523/$path"
  done
done > "$work/wrk.txt"
```

[计时原始记录](times.json)每条来自一次全新的 curl 进程。两个接口各预热一次，随后交替改变先后顺序，测 21 对。每次验证内容与顺序。客户端按事件之间的空行组装完整事件，按 JSON 解码 `data`。此解析器只覆盖本例单个数据字段，未实现 SSE 的多行、断线续传与重连。使用原生浏览器 EventSource 时，收到 `done` 后主动关闭连接，以免反复请求。

| 21 次中位数，毫秒 | curl 收到首字节 | curl 完成 | 启动进程至首条可读 | 启动进程至末条可读 |
| --- | ---: | ---: | ---: | ---: |
| 普通 | 123.330 | 123.347 | 129.012 | 129.012 |
| 事件流 | 0.582 | 123.968 | 47.411 | 129.544 |

前两列使用 curl 的计时起点。后两列还计入启动进程和通过管道读取的开销。普通接口以读完数组作为可用条件。事件流以读取完整事件边界为准。这里只测客户端读到数据，未测浏览器绘制。

[wrk 输出](wrk.txt)按完整 HTTP 响应计数，一个线程，单个服务进程，两种并发数每种接口各跑一次。wrk 复用连接，此处响应会结束。若改成长期开着的流，请单独统计每秒事件数与事件间隔。这组回环测试说明异步等待可以重叠，不能估计生产环境跨网吞吐量或推断两种方案谁的极限性能更高。
