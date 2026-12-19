"""Build twelve synthetic English-language bookshop sheets. No external fonts or images."""
import argparse
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

# Branch, category, chart color, Monday count, Friday count, Friday damaged count
SHEETS = [
    ("Campus","Textbooks","blue",14,23,2),
    ("Campus","Textbooks","orange",21,16,3),
    ("Campus","Comics","orange",17,27,4),
    ("Campus","Comics","blue",12,18,1),
    ("Harbor","Textbooks","orange",11,29,8),
    ("Harbor","Textbooks","blue",24,26,5),
    ("Harbor","Comics","blue",27,12,6),
    ("Harbor","Comics","orange",15,24,2),
    ("Garden","Textbooks","blue",22,18,4),
    ("Garden","Textbooks","orange",19,23,7),
    ("Garden","Comics","orange",28,10,1),
    ("Garden","Comics","blue",16,29,3),
]


def build(file):
    if file.exists():
        raise FileExistsError(file)
    canvas=Canvas(str(file),pagesize=(512,512),invariant=1)
    canvas.setTitle("Store returns | Twelve practice sheets")
    canvas.setAuthor("Bookshop classroom")
    ink,muted,pale = "#142F40","#355769","#DBE4EA"
    def label(x,y,msg,size,color=ink,bold=False,align="left"):
        canvas.setFillColor(HexColor(color))
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        {"left":canvas.drawString,"right":canvas.drawRightString,
         "center":canvas.drawCentredString}[align](x,y,msg)
    def line(x,y,end,top,color=pale):
        canvas.setLineWidth(0.8)
        canvas.setStrokeColor(HexColor(color))
        canvas.line(x,y,end,top)
    for i,(branch,topic,hue,mon,fri,damaged) in enumerate(SHEETS,1):
        accent = {"blue":"#1766AE","orange":"#D55F12"}[hue]
        label(36,470,"BOOKSHOP    /    STORE RETURNS",11,muted,True)
        label(476,470,f"{i:02}   /   12",11,muted,True,"right")
        line(36,456,476,456)
        label(36,414,branch,34,ink,True)
        label(476,414,topic,25,ink,True,"right")
        label(36,373,"Returned copies",17,muted,True)
        for n in range(0,31,5):
            x=132+11*n
            line(x,247,x,348)
            label(x,229,str(n),12,muted,False,"center")
        for day,n,y in [("Monday",mon,309),("Friday",fri,260)]:
            label(36,y+7,day,15,ink)
            canvas.setFillColor(HexColor(accent))
            canvas.rect(132,y,11*n,27,fill=1,stroke=0)
        label(36,186,"Friday inspection",17,muted,True)
        line(36,171,476,171,muted)
        for x,title,value in [(100,"Returned",fri),(256,"Damaged",damaged),(412,"Reshelved",fri-damaged)]:
            label(x,145,title,14,muted,False,"center")
            label(x,99,str(value),24,ink,True,"center")
        line(36,134,476,134)
        line(36,81,476,81,muted)
        label(36,45,"Practice data",11,muted,True)
        label(476,45,"Separate batches by bar color.",11,muted,False,"right")
        canvas.showPage()
    canvas.save()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    build(parser.parse_args().output)
