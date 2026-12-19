# 11.9 · 从两栏练习册抽取八个字段

[查看第一组混合页](01-mixed.pdf)。所有练习题由脚本直接绘制，不含外部文件或个人资料。每份为单页 PDF，左侧参考表、柱状图和右侧实测表、分式、实验编号共同组成一页。示例原文使用英文、数字与公制单位。

## 只核算已有记录

在仓库根目录用 Python 3.12 运行以下命令。只需标准库，无需模型或网络。

```sh
python3.12 tools/eval_book_11_9.py
```

`forms.json` 里每行依次记录文件名、生成原题时的字段值、三个方案的原始预测、补读的框名和分段计时。所有坐标见脚本 `BOX`，原点在左上，单位为排版点。`reference` 是左栏 C 路程，`trial` 是右栏 C 时间，`distance` 是右栏 C 路程，`unit` 是其单位。`numerator`、`denominator` 和 `speed` 对应右下分式中的分子、分母和结果，`code` 是实验编号。字段值均为字符串。

## 重新生成与实测

```sh
unset PYTHONPATH
D=$(mktemp -d)
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install reportlab==4.4.10 pypdfium2==5.15.2 pdfplumber==0.11.9 \
  pdfminer.six==20251230 Pillow==13.0.0 rapidocr-onnxruntime==1.4.4 \
  opencv-python==5.1.0.95 onnxruntime==1.32.0 numpy==2.5.5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -B tools/eval_book_11_9.py --out "$D/forms.json" --pdfs "$D/pages"
"$PY" - "$D/forms.json" <<'PY'
import json,sys
from pathlib import Path
def content(p):
    doc=json.loads(Path(p).read_text())
    for row in doc["rows"]:
        del row["ms"]
    return doc
assert content(sys.argv[1])==content("docs/experiments/11-9/forms.json")
print("20 forms matched")
PY
```

记录中保留了 RapidOCR 包内三个 ONNX 文件的 SHA-256。方向分类关闭，整页路径使用检测和识别，局部路径只用识别器。CPU 单线程，渲染使用 PDFium。若不同平台的字体回退、图像缩放或识别结果不一致，请对照字段原值并检查模型摘要。另用 `pdftoppm -singlefile -png -scale-to 1000 "$D/pages/01-mixed.pdf" "$D/check"` 检查版面。可以将文件名换成任一题。正文示意由 `python3.12 tools/make_figs_11_9.py` 从结果记录生成，会覆盖对应 SVG。

## 比较的边界

- 五组题共用一个模板，每组分别保留文字、右栏图像、整页图像和低清整页图像。20 份并非 20 个独立模板。三种方法共用已知区域，不能据此证明会自动定位未知表格。
- 在制作模板时，速度字段原先的左界为 506，连等号也被圈入。核对原页后移到 521，并收紧分式的框，重新跑完所有方法。给定最终区域后不按字符值移动框。成绩只适用于这份已校准模板。
- 只做 Unicode NFC 和删除空白的处理，逐字段精确匹配，漏读计错。整页 OCR 把等号连同数字放在同一个检测结果里，20 个速度值因此全部失分。`repair` 是检查完结果才加的对照。它只在速度项为等号紧接纯数字时删除等号。不能拿修复后的同题成绩当独立验证。
- `ms` 里的 `text` 为取词与归格，`render` 为两倍渲染，`whole_ocr` 为整页识别及归格，`crop_ocr` 为局部补读。整页方案取渲染与整页识别之和，局部方案先算文字，只在缺字段时计入渲染和局部补读。两个方案共用渲染，未做独立冷启动计时。文件制作、模型初始化和加载未计入。

## 进阶实验　平移与图文冲突

沿用上面锁定的 Python 与依赖版本，运行下面三行。第一行只需标准库。后两行在同一终端中复用上面定义的 PY 和 D，重新计算并比较结果。

```sh
python3.12 tools/perturb_book_11_9.py
"$PY" -B tools/perturb_book_11_9.py --out "$D/perturb.json"
cmp "$D/perturb.json" docs/experiments/11-9/perturb.json
```

五题各用清晰与低清扫描两种，均先按两倍渲染。清晰文字版第一题页首像素横向 [60,560)、纵向 [76,150) 是参照。每张图独立平移七次，在左上 640 × 240 像素搜索最佳相关位置，扣除原坐标、除以二、取整得到两个方向的估计位移。每页的 shifted 里，dy 是给定纵向位移，guess 是从抬头估计的横纵位移，fixed 和 registered 分别是原框与移动框的八格原始识别值。模型文件摘要与 forms.json 校验。只在本模板下测试平移，页眉未参与字段答案。

同一页的 pairs 另外生成三份 PDF，文字层分别正确、只把速度换成下一组的、八个字段都换成下一组的。图像和文字按相同版式固定放置。仅在内存中渲染，rgb 记录 RGB 原始字节摘要。text 记录 pdfplumber 归格结果，pixels 为重新从渲染图裁读的结果。用 truth 判定文字层是否正确，用两种提取结果是否冲突触发核对，脚本分别报告只看速度和核对八格的计数。这 30 份文件仍是同十页的变体。两种提取方法可能犯相同错误。
