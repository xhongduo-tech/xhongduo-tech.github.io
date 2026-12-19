# 两个视觉前缀与七个颜色候选

在仓库根目录运行 `python3.12 tools/train_book_11_3.py` 可离线复算三次记录，使用标准库。各行给出与主答案完全相符的题数、百分比、对十名标注者逐一留一的简化得分百分数，以及模型预测的类别分布。色号从 0 开始，依次为红、蓝、绿、棕、黄、白、黑。主答案筛选、固定七选一、未做完整官方标点与同义处理，均会使分数与公开 VQA 榜单不可比。

## 准备原始资料

只下载有权使用的材料，遵守各来源与原始图像的使用条件。研究教学示例，参阅 [LLaVA-Instruct-150K 数据卡](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K)、[COCO](https://cocodataset.org/)、[VQAv2 分片](https://huggingface.co/datasets/lmms-lab/VQAv2) 和 [SmolLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)。不发布原图、原始问答或模型权重。使用两个 Python 3.12 环境分开提特征和训练。以下命令在同一个 shell 运行。

```sh
D=$(mktemp -d)
mkdir -p "$D/imgs" "$D/model" "$D/clip" "$D/follow"
python3.12 -m venv "$D/enc"
python3.12 -m venv "$D/trainer"
enc="$D/enc/bin/python"
tp="$D/trainer/bin/python"
"$enc" -m pip install numpy==2.3.5 onnxruntime==1.32.0 tokenizers==0.22.2 Pillow==13.0.0 pyarrow==26.0.1
"$tp" -m pip install torch==2.16.0 transformers==5.23.0 numpy==2.5.5
v=tools/train_book_11_3.py
llava=https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/9d451dc7629cfe0469f6ae4432b765cd603d5fcb
curl -fsSL --range 0-3000000 "$llava/conversation_58k.json" -o "$D/q58"
"$enc" "$v" --data "$D" --list > "$D/ids"
while read -r id
do
  curl -fsSL --retry 3 "https://s3.amazonaws.com/images.cocodataset.org/train2017/$id.jpg" -o "$D/imgs/$id.jpg"
done < "$D/ids"
vqa=https://huggingface.co/datasets/lmms-lab/VQAv2/resolve/32665d35052eb4a6d4414851c3c829a72754915a/data
curl -fsSL "$vqa/validation-00000-of-00068.parquet" -o "$D/vqa.pq"
curl -fsSL "$vqa/validation-00001-of-00068.parquet" -o "$D/follow/vqa.pq"
ln -s ../imgs "$D/follow/imgs"
ln -s ../q58 "$D/follow/q58"
ln -s ../vqa.pq "$D/follow/pilot.pq"
clip=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523
for f in tokenizer.json preprocessor_config.json onnx/text_model_quantized.onnx onnx/vision_model_quantized.onnx
do
  curl -fsSL "$clip/$f" -o "$D/clip/$(basename "$f")"
done
lm=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac
for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
  curl -fsSL "$lm/$f" -o "$D/model/$f"
done
```

## 从原图到预测

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$enc" "$v" --data "$D" --clip "$D/clip" --features "$D/a.npz"
"$enc" "$v" --data "$D/follow" --clip "$D/clip" --features "$D/b.npz"
"$tp" "$v" --features "$D/a.npz" --model "$D/model" --out "$D/pilot.json"
"$tp" "$v" --features "$D/b.npz" --model "$D/model" --out "$D/prefix.json"
"$tp" "$v" --features "$D/b.npz" --model "$D/model" --out "$D/later.json" --follow
```

图像保留宽高比，填边到 224 像素正方形，量化 CLIP 只取 512 维全局向量。按训练特征均值中心化，再做单位化并乘以 512 的平方根。CLIP 推理以 10 张为一批，训练与开发图按类别顺序共同编码，外部测试图单独编码。LLM 采用 FP32、CPU 两线程。优化器和打乱种子见脚本。评估取冒号后的下一个词，只比较七个带前置空格的英文色词。`blind` 只有问题，`paired` 放入对应图，`shuffled` 沿题序循环错位一张，`prototype` 仅用训练图片按颜色分组的均值做余弦最近类匹配。后者在初测后补作诊断。

初测固定八轮。看到第一批测试成绩后才设计第二轮实验，两个版本均训练四十轮，从 28 张开发图中选答对数最高的最早轮次，最终测试排除第一分片出现的所有图片编号。`images` 留下训练和开发图的编号、标签、归属与摘要，`test_ids` 对应题号，`votes` 每行是十份原始答案逐色完全匹配的次数。未匹配到七色的票也计入十份的分母。不同硬件和量化后端可能导致名次差异。
