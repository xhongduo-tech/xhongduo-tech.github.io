# 14.1 同一份活动记录的三种读法

这是借鉴 [RULER](https://arxiv.org/abs/2404.06654) 的教学对照，未运行其官方题库。CPU、Python 3.12、PyTorch 2.16.0、Transformers 5.23.0，三线程，FP32，SDPA，关闭持久缓存，用 [SmolLM2-135M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)。在仓库根目录新建隔离环境并按 [13.6](../13-6/README.md) 取得同一模型。权重校验值写在脚本和记录中。

```sh
python3.12 -m pip install torch==2.16.0 transformers==5.23.0 safetensors==0.8.0
d=$(mktemp -d)
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir "$d/model"
for style in choices stem rivals
do
  python3.12 tools/context_book_14_1.py "$d/model" "$d/$style.json" --style "$style"
done
python3.12 tools/make_figs_14_1.py
```

[生成和推理](../../../tools/context_book_14_1.py)按固定种子 1401 构造英文词元序列。三组输出分别写新文件，最后的[绘图程序](../../../tools/make_figs_14_1.py)读取仓库内已发布的记录、检查完整性并重建图。可先比较临时目录与本目录同名文件。不同硬件上原始分数可能有小差异，先按行前五项对齐，再核对第六项和第七项。脚本每完成一种任务写一次中间结果，最终应为 240、240、60 行。

## 读一行原始记录

`rows` 内依次是总输入词元数、任务、线索区域（0/1/2）、真值编号、线索起始位置列表（从零起）、四项中得分最高者的编号、全词表最高分的词元 ID、四个原始分数（保留五位小数）。颜色依次是 red、blue、green、yellow。均加一个前导空格，每种在该分词器中只占一个词元。模型只做一次前向，不采样。四选一准确率使用第六项与第四项比较。第七项要与 `ids` 中真值对应的词元 ID 比。即使两项不等，也有可能后续生成才出现正确颜色。

- [choices](choices.json) 固定在问题后列出四种颜色，助手以通用答句开头。
- [stem](stem.json) 取消候选颜色列表，改用与问题匹配的答句开头。该写法是在看过第一轮和 256 长度单条查找的多种问法后选用的。两处变化一起发生，不能分别归因，也没有独立调参集。
- [rivals](rivals.json) 沿用第二组的单条查找，用 E1、E3、E5 的记录取代相同数量的填充词元，保持 E7 的起始位置、目标、输入长度和问题不变。三条分别使用另外三种颜色，顺序按真值循环移动。干扰项与正确值的位置关系没有穷举。

候选答案、问句和助手开头占用输入长度，改变模板也会改变填充长度。线索插入点按剩余填充的 12%、50%、88% 附近计算，具体位置以每行记录为准。为严格控制词元数，填充文本可在词元边界被打断，不能视为自然行文。单条查找与变量追踪在没有干扰记录时整段资料只有一种颜色。交集与投票题有固定排列，最常出现的颜色也可能给出捷径。成绩用于比较条件，不能代替独立自然文档测量、自由生成评分或服务的最大性能指标。
