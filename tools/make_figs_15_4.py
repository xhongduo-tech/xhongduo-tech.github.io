"""从毕业项目的记录重画学习曲线、检索示意和答辩图。"""
import json
from pathlib import Path
import sys


def note(x,y,s,size=30):
    return f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>'


def box(x,y,w,h,css,label):
    return (f'<rect class="{css}" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>'
            +note(x+w//2,y+h//2+10,label))


def draw(out,name,h,alt,items):
    path=out/"content/book/15-4/figs"/f"{name}.svg"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{alt}" '
                    f'viewBox="0 0 720 {h}" style="min-width:0">'+"".join(items)+"</svg>\n")


def curves(src,out):
    data=json.loads((src/"stories.json").read_text())
    items=[note(360,43,"验证损失，越低越好")]
    for v in range(2,7):
        y=70+(6-v)*72
        items.extend([f'<path class="ln" d="M70 {y}H662"/>',note(36,y+10,str(v))])
    for v in range(0,241,40):
        items.append(note(70+v*2.45,445,str(v)))
    items.append(note(360,493,"更新次数"))
    for row,css,title,x in zip([data["runs"][1],data["runs"][3]],["cb","ca"],
                                  ["宽度 128","宽度 384"],[126,416],strict=True):
        points=" ".join(f'{70+2.45*r["step"]:.2f},{70+(6-r["dev"])*72:.2f}' for r in row["history"])
        items.extend([f'<polyline class="{css}" style="fill:none;stroke-width:5" points="{points}"/>',
                      box(x,520,190,55,css,title)])
        for p in points.split():
            x0,y0=p.split(",")
            items.append(f'<circle class="{css}" cx="{x0}" cy="{y0}" r="6"/>')
    draw(out,"curve",598,"峰值学习率 0.001 下，两个宽度的验证损失变化。",items)


def pipeline(src,out):
    data=json.loads((src/"rag.json").read_text())["rows"]
    rows=[r for r in data if r["kind"]=="public"]
    n={k:sum(r[k][0]==r["gold"] for r in rows) for k in ("sparse","dense","fusion","rerank")}
    items=[box(104,14,512,66,"c0","解析 → 分段 → 权限与版本"),
           '<path class="ln" d="M360 80V101H180V128M360 101H540V128M180 194V218H540V194M360 218V244M360 310V355M360 421V466"/>',
           box(37,128,286,66,"cb",f'关键词首位 {n["sparse"]}'),
           box(397,128,286,66,"cw",f'向量首位 {n["dense"]}'),
           box(152,244,416,66,"cp",f'名次融合首位 {n["fusion"]}'),
           box(152,355,416,66,"ca",f'字段重排首位 {n["rerank"]}'),
           box(86,466,548,66,"c0","核对来源 → 引用作答或停下")]
    draw(out,"pipeline",554,"从一百道有公开证据的题，统计各检索路径把来源段排在首位的次数。",items)


def map15(out):
    items=[note(360,46,"从一个错误答案往回查")]
    labels=[("12、13", "如何判错，允许做什么"),("9、10、11","怎样提供服务、使用资料"),
            ("6、7、8","怎样训练和调整模型"),("3、4、5","怎样表示语言、计算分数"),
            ("1、2","计算和程序能否复现")]
    for i,(num,msg) in enumerate(labels):
        y=78+i*100
        if i:
            items.append(f'<path class="ln" d="M355 {y-34}V{y}"/>')
        items.extend([box(18,y,185,66,"cb",num),box(215,y,487,66,"c0",msg)])
    items.append(box(18,586,684,70,"ca","14、15　换一个条件，重做实验与发布判断"))
    draw(out,"map",682,"按读者问题组织的十五部分关系图。",items)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    out=Path(sys.argv[1]) if len(sys.argv)>1 else root
    src=root/"docs/experiments/15-4"
    curves(src,out)
    pipeline(src,out)
    map15(out)
