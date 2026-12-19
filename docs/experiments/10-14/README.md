# 十二页报表的选页与读数

在仓库根目录运行 `python3.12 tools/eval_book_10_14.py`。只需标准库、[报表](returns.pdf)与[逐题记录](cpu.json)，不会启动模型。它复算页号、数值、引用、读数与所选页的一致性、平均 nDCG@3、策略改选和用量。它不能凭排名反推原始向量，也不重新测量耗时。

## 资料与题目

三家虚构书店各有两类图书，每类有蓝、橙两批退书，颜色只画在柱子上。每页的上图是周一、周五退回数量，下表列出周五退回、损坏、重新上架的册数。每页两题，问周一退回数或周五损坏数。英文题是为了匹配所选编码器和 OCR 字库。题号和金标准见[评测脚本](../../../tools/eval_book_10_14.py)的 `KEY`。可用 [ReportLab 生成脚本](../../../tools/make_book_10_14.py)另存练习 PDF。

## 重跑

实测使用 Apple M6 CPU、16 GiB、Python 3.12.16，Poppler 26.11.0 的 `pdftoppm` 在 PATH 里。先准备 Poppler、独立环境和下面这些公开文件，约 1 GB 权重和字库，另需模型服务及 Python 依赖。源码固定了五份下载文件的 SHA-256。这里按 macOS 或 Linux 的 shell 写，网络慢时可在空目录分次下载。依赖和文件下载需要联网。

```bash
python3.12 -m venv .venv-sheets
py=.venv-sheets/bin/python
"$py" -m pip install numpy==2.3.5 Pillow==13.0.0 reportlab==4.4.10 \
  tokenizers==0.22.2 onnxruntime==1.32.0 tesserocr==2.13.0
"$py" tools/make_book_10_14.py my-returns.pdf
work=$(mktemp -d)
mkdir "$work/mini" "$work/vision"
t=https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9
v=https://huggingface.co/Qdrant/colmodernvbert/resolve/b2e872d04c5c456ae798598b293b2da153eb4223
o=https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd
curl -fLsS "$o/eng.traineddata" -o "$work/eng.traineddata"
curl -fLsS "$t/tokenizer.json" -o "$work/mini/tokenizer.json"
curl -fLsS "$t/onnx/model_quantized.onnx" -o "$work/mini/model_quantized.onnx"
curl -fLsS "$v/tokenizer.json" -o "$work/vision/tokenizer.json"
curl -fLsS "$v/model_v2.onnx" -o "$work/vision/model_v2.onnx"
```

另开终端，按 [10.1.4 的通用模型启动方法](../../../content/book/10-1/4.md#n08)启动本机 llama.cpp b13368，使用 Qwen2.5-0.5B-Instruct Q4_K_M、单槽、温度 0、种子 0。服务只监听 127.0.0.1:18429。在刚准备好 `work` 的终端继续执行，输出需选新文件。实际读取随书的 PDF，不使用另存的副本。

```bash
"$py" -B tools/eval_book_10_14.py --run "$work" --out my-sheets.json
```

Tesseract 为 5.5.4。若安装平台没有对应二进制轮子，需要另装兼容的 Tesseract 与 Leptonica 开发库。Poppler 的字体替换会改变像素，版本、设备、负载和本机服务都可能改变结果。脚本逐页给 Tesseract 读 144 DPI 图像，未从 PDF 读取文字。视觉编码采用单张 512 像素方图，不切额外局部图，按 [FastEmbed 的 ColModernVBERT 预处理](https://github.com/qdrant/fastembed/blob/main/fastembed/late_interaction_multimodal/colmodernvbert.py)组织单图占位符、检索问句和图像归一化。

## 如何比较

每个问题按 text、vision、pooled、agent、intent、color 的顺序各跑一次。分别代表 OCR 后的 MiniLM、全量 ColModernVBERT 晚交互、视觉均值候选前六后晚交互、模型直接选择动作、模型提取目标颜色再由程序判断、固定单词过滤。后三者都从相同的文字排名开始，过滤仅重用已算的排名和图色，不另建模型。颜色取自周一柱子固定位置。agent 和 intent 每题各调用一次语言模型，只能选预设动作或颜色。先试直接选动作，观察到全部停在首次结果，再加拆分意图对照。这里保存的是加入对照后六路同场的一次重跑。所有题都用于演示和诊断，不是独立泛化评估。

只取首选页交给相同的读数程序。图题从已知起点数周一柱长，在 144 DPI 下每册占 22 像素。表题截取固定坐标交给数字识别。题型由程序提供，读数程序接触不到期望页码和答案。各题记录 search_us 与 read_us，合计包含查询编码、排序、需要时的回环模型请求和读数。PDF 渲染、模型加载、建索引单独处理。顺序未轮换，也没有重复测量吞吐，不要用两组相近时延判断性能胜负。数组字节数不含模型、图片和进程开销。
