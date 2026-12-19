# 11.7 · 四份公开配置和二十个指书时刻

从仓库根目录运行。Python 3.12.16，仅用标准库。第一条命令离线读取 `omni.json`，打印配置摘要、视觉位置数与手势匹配数，逐条核对手势。后两步在线读取四个固定版本的 `config.json`，验证每份文件的 SHA-256，复算后与本章记录逐字节比较。脚本不下载模型权重，不执行模型代码。

```sh
python3.12 tools/inspect_book_11_7.py
D=$(mktemp -d)
python3.12 tools/inspect_book_11_7.py --out "$D/omni.json"
cmp "$D/omni.json" docs/experiments/11-7/omni.json
```

也可以把四份原始文件分别存为 `$D/janus/config.json`、`$D/bagel/config.json`、`$D/qwen25/config.json` 和 `$D/qwen3/config.json`，运行 `python3.12 tools/inspect_book_11_7.py --local "$D" --out "$D/local.json"`。下载链接在记录的 `models` 内，校验值对应完整原始字节，重新排版后的 JSON 会触发校验失败。

`cases` 的键是加到语音记录上的毫秒偏移。每行依次为原始时间、按偏移后时间找到的相机帧时间、原始指向和相机帧指向。相机 5 帧每秒，起始为零。指向每个整秒交替，手势识别和音节识别假定完全正确。四套大模型没有参与这个对照。视觉位置按八帧 448 像素正方形画面推导，不含首尾标记。

`python3.12 tools/make_figs_11_7.py` 从第十行记录生成正文插图，会覆盖同名 SVG。
