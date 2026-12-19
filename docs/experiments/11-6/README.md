# 真实语音转写与合成语音盲听

在仓库根目录运行 `python3.12 tools/eval_book_11_6.py`，仅用标准库即可按 [metrics.json](metrics.json) 复算逐词编辑数、两种语速的总时长和回转写。`asr` 每行保存语料编号、说话人、采样点数和两种处理的统计量，不含朗读音频或全文。`edits` 从左到右分别为总数、替换、删除和插入。`tts` 中的 `heard` 来自转写模型，不是人的听写。若准备亲自盲听，先不要查看 TTS 记录和答案。

## 原件、来源及处理

- [LibriSpeech ASR corpus](https://www.openslr.org/12/) 由 Vassil Panayotov、Guoguo Chen、Daniel Povey、Sanjeev Khudanpur 等整理，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。使用 [Hugging Face 的小型验证样本](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) 全部 73 条。仅一名朗读者。原件 16 kHz，增加一档合成高斯白噪声，不发布处理后的原始音频。该样本不是官方整套测试集。
- [Whisper tiny.en 的 CTranslate2 转换](https://huggingface.co/Systran/faster-whisper-tiny.en)。CPU FP32，两线程，英语，单路贪心，温度 0，不启用语音活动检测和上文提示。时钟覆盖调用到枚举全部片段，不含载入权重、音频解码、加噪与打分。词表规范为小写、删英文撇号、按连续英文字母与阿拉伯数字分词。动态规划遇到最小代价并列按对角线、删除、插入优先。
- [Piper 英语单说话人模型](https://huggingface.co/rhasspy/piper-voices/blob/c6f97394e50f7b497d4c739188a49a0f1b532767/en/en_US/ljspeech/medium/MODEL_CARD) 的训练来源 [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) 标注为公有领域。七条原创书店短句各合成两遍。未使用参考音频或克隆说话人。时长系数 1 和 0.72，随机项均设为零。保存前把峰值归一到 24,000，写成每秒 22,050 样本、单声道、16 位有符号 PCM。用带抗混叠滤波的 320/441 有理比重采样，把试听信号送给同一 Whisper。

## 完整实验

以下脚本使用固定模型版本，不上传声音。实测 Python 3.12.16、macOS、Apple Silicon。暂存目录需有模型和输出空间。生成结果保留在本地。

```sh
D=$(mktemp -d)
mkdir -p "$D/ls" "$D/fw" "$D/pv"
python3.12 -m venv "$D/env"
PY="$D/env/bin/python"
"$PY" -m pip install numpy==2.5.5 scipy==1.18.1 onnxruntime==1.32.0 faster-whisper==1.2.1 piper-tts==1.9.2 soundfile==0.14.0 pyarrow==26.0.1 av==19.1.0 tokenizers==0.23.3 ctranslate2==4.9.4
lsbase=https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean
fwbase=https://huggingface.co/Systran/faster-whisper-tiny.en/resolve/0d3d19a32d3338f10357c0889762bd8d64bbdeba
pvbase=https://huggingface.co/rhasspy/piper-voices/resolve/c6f97394e50f7b497d4c739188a49a0f1b532767/en/en_US/ljspeech/medium
f=validation-00000-of-00001.parquet
curl -fsSL "$lsbase/$f" -o "$D/ls/$f"
for f in model.bin tokenizer.json config.json vocabulary.txt
do
  curl -fsSL "$fwbase/$f" -o "$D/fw/$f"
done
for f in en_US-ljspeech-medium.onnx en_US-ljspeech-medium.onnx.json
do
  curl -fsSL "$pvbase/$f" -o "$D/pv/$f"
done
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
"$PY" tools/eval_book_11_6.py --root "$D" --out "$D/demo" > "$D/result.log"
printf '%s\n' "$D/demo/listen.html"
```

## 怎样试听

在浏览器打开最后一行指向的 `listen.html`。把 14 个 WAV 与它放在同一目录。先调低音量，选择安静环境和相同设备。固定种子 116 打乱顺序，评分前页面只展示编号。对每段声音按自然程度给 1 至 5 分，从很差、较差、一般、良好到优秀。逐条听完再揭晓两组的个人平均分。评分仅在页面中暂存，不联网，关闭后清除。

这是一份课堂试听练习。没有招募真人评审，也没有收集听感评分。正式主观研究还需多名独立听众、顺序平衡、设备环境控制和不确定性报告。语速本身可以听出，编号只能隐藏设置标签。不要把示例测试按钮用的虚拟分数当作真实评分。`python3.12 tools/make_figs_11_6.py` 从留档样本数重绘七组时长。
