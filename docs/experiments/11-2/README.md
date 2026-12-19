# CLIP 双向检索与分类

从仓库根目录运行 `python3.12 tools/eval_book_11_2.py`，仅用标准库核对分数。`metrics.json` 中 `prediction` 每个字符是一张图的预测类别，真实类别是从零开始的位置模 10，顺序见 [11.1](../11-1/README.md)。`first` 是前十张图的全类别相似度，`means` 是按真实类别取平均。`test_ids` 和 `train_ids` 各自相对于独立的官方数据文件序列。`matrix` 行为 [练习册](../10-14/returns.pdf) 页码，列与 `captions` 对应，图文同序，按列检索图片，按行检索说明。

## 完整重跑

本机使用 Python 3.12.16、CPU 和 Poppler 26.11.0。先确保 PATH 中有 `pdftoppm`。以下命令在临时目录下载 [Xenova 转换的量化模型](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523)及 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)。如已有 11.1 的数据，可复用该归档。脚本校验四个配置和权重文件的 SHA-256 及数据归档的官方摘要。

```sh
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install numpy==2.3.5 onnxruntime==1.32.0 tokenizers==0.22.2 Pillow==13.0.0
base=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523
for f in tokenizer.json preprocessor_config.json onnx/text_model_quantized.onnx onnx/vision_model_quantized.onnx
do
  curl -fsSL "$base/$f" -o "$D/$(basename "$f")"
done
data="$D/cifar-10-binary.tar.gz"
curl -fsSL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o "$data"
"$PY" tools/eval_book_11_2.py --data "$data" --clip "$D" --out "$D/metrics.json"
```

练习册按 144 dpi 渲染。所有图片都是正方形，以 RGB 双三次插值缩放至 224 像素见方。视觉每批最多 10 张，文字逐条输入。量化后端、批次、PDF 渲染和插值均可能影响接近的名次。图文检索沿用冻结的原模型。只有 `initial` 与 `trained` 两行涉及额外投影层，分别对应随机初始化与 400 步后。种子 112，每批一类一张，用普通照片模板，训练只取官方训练集每类前 100 张。模板结果为同一测试子集上的描述性比较。

执行 `python3.12 tools/make_figs_11_2.py` 将从仓库记录的 `rows.trained.means` 重新生成插图。
