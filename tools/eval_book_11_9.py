"""Generate and parse 20 local PDFs using a fixed form, no network or uploaded pages."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
W, H = 600, 760
# Each fixed region uses PDF points, measured from the top left. No answer values here.
BOX = {
    "reference": (148, 289, 209, 321),
    "trial": (392, 289, 452, 321),
    "distance": (466, 289, 516, 321),
    "unit": (524, 289, 572, 321),
    "numerator": (440, 437, 501, 466),
    "denominator": (440, 479, 501, 507),
    "speed": (521, 450, 562, 493),
    "code": (422, 587, 554, 622),
}
TYPES = ("text", "mixed", "scan", "small")
RUNS = [
    ("4827", 12, 3, 15, 1, "cm"),
    ("5718", 15, 4, 12, 2, "mm"),
    ("6384", 16, 2, 18, 1, "cm"),
    ("8042", 14, 5, 13, 1, "mm"),
    ("2596", 17, 3, 11, 2, "cm"),
]


def values(run):
    code, v, t, ref, rt, unit = run
    return dict(zip(BOX, map(str, (3*rt*ref, 3*t, 3*t*v, unit, 2*t*v, 2*t, v, code))))


def raster(pdf, scale):
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(pdf) as doc:
        page = doc[0]
        img = page.render(scale=scale).to_pil().convert("RGB")
        page.close()
    return img


def create(sample, kind):
    from io import BytesIO
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.colors import HexColor
    from PIL import ImageFilter
    fp = BytesIO()
    c = Canvas(fp, pagesize=(W,H), invariant=1, pageCompression=1)
    c.setTitle("Bookshop laboratory | Cart speed")
    if kind != "text":
        pic = raster(create(sample,"text"), 1 if kind=="small" else 2)
        if kind=="small":
            pic = pic.resize((396,502)).convert("L").filter(ImageFilter.GaussianBlur(.5))
        if kind=="mixed":
            pic = pic.crop((600,320,1200,1300))
        else:
            c.drawImage(ImageReader(pic),0,0,W,H)
            c.save()
            return fp.getvalue()
    code, v, t, ref, rt, unit = sample
    teal, ink, mist, hint = "#11685e", "#172739", "#e4f4f0", "#44566b"

    def put(x,y,s,size=13,fill=ink,bold=False,center=False):
        c.setFillColor(HexColor(fill))
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        (c.drawCentredString if center else c.drawString)(x,H-y,str(s))

    def rect(x,y,w,h,fill):
        c.setFillColor(HexColor(fill))
        c.rect(x,H-y-h,w,h,stroke=0,fill=1)

    rect(35,33,33,4,teal)
    put(35,63,"FIELD NOTES     /     CART LAB",12,teal,True)
    put(35,108,"How fast did the cart travel?",28,ink,True)
    put(35,138,"Compare the two runs. Read the units on the right before you calculate.",14,hint)
    for side in range(2):
        x=35+278*side
        if side and kind=="mixed":
            c.drawImage(ImageReader(pic),300,H-650,300,490)
            continue
        speed, interval, u = (v,t,unit) if side else (ref,rt,"mm" if unit=="cm" else "cm")
        put(x,188,"02    Measured run" if side else "01    Reference run",17,teal,True)
        rect(x,205,252,29,mist)
        for j,row in enumerate([("Mark","Time (s)","Travel","Unit")]+[
                (a,i*interval,i*interval*speed,u) for i,a in enumerate("ABC",1)]):
            if j:rect(x,228+32*j,252,.6,"#b1c6c1")
            for dx,value in zip((30,109,178,233),row):
                if side==0 and dx==109:dx=89
                if side==0 and dx==178:dx=143
                if side==0 and dx==233:dx=216
                put(x+dx,224+32*j,value,12 if j==0 else 15,ink,j==0,True)
        put(x,361,"Use marks A and C.",14,ink,True)
        if side:
            put(x,386,"Divide the change in distance by",13,hint)
            put(x,405,"the time between the two marks.",13,hint)
            put(x+29,477,"Speed",14,teal,True)
            put(414,477,"=",16,ink,True)
            put(473,459,2*t*v,18,ink,True,True)
            rect(444,470,58,1.4,ink)
            put(473,498,2*t,18,ink,True,True)
            put(511,477,"=",16,ink,True)
            put(542,477,v,19,ink,True,True)
            put(x+29,532,"Units per second",12,hint)
            rect(x,571,252,67,mist)
            put(x+18,611,"Run ID",13,teal,True)
            put(489,612,code,20,ink,True,True)
        else:
            put(x,386,"Reference distance by mark",13,hint)
            base=575
            rect(x+16,base,220,1.2,hint)
            for i in range(1,4):
                bx=x+21+(i-1)*75
                ht=44*i
                rect(bx,base-ht,50,ht,teal)
                put(bx+25,base-ht-9,i*interval*speed,14,ink,True,True)
                put(bx+25,base+21,"ABC"[i-1],13,hint,False,True)
            put(x,629,"Each bar uses the left table's unit.",13,hint)
    rect(35,662,530,1,teal)
    put(35,689,"CHECK",12,teal,True)
    put(104,689,"Which distance belongs to mark C in the measured run?",13,ink)
    put(35,727,"BOOKSHOP WORKSHEETS     /     MOTION",10,hint,True)
    c.save()
    return fp.getvalue()


def clean(value):
    # Whitespace only. No unit correction, confusable substitution or answer lookup.
    return re.sub(r"\s+","",normalize("NFC",value))


def extract(words):
    return {key:clean("".join(s for x,y,s in sorted(words) if l<=x<r and top<=y<bottom))
            for key,(l,top,r,bottom) in BOX.items()}


def pdf_words(raw):
    import pdfplumber
    from io import BytesIO
    with pdfplumber.open(BytesIO(raw)) as pdf:
        return [((w["x0"]+w["x1"])/2,(w["top"]+w["bottom"])/2,w["text"])
                for w in pdf.pages[0].extract_words()]


def ocr_page(img,engine):
    import numpy as np
    result,_=engine(np.asarray(img)[:,:,::-1].copy(),use_cls=False)
    return [(float(np.mean(box,axis=0)[0])/2,float(np.mean(box,axis=0)[1])/2,s)
            for box,s,conf in (result or [])]


def crop_text(img,box,engine):
    import numpy as np
    patch=img.crop(tuple(v*2 for v in box))
    result,_=engine(np.asarray(patch)[:,:,::-1].copy(),use_det=False,use_cls=False)
    return clean(result[0][0]) if result else ""


def test(outdir):
    from importlib.metadata import version
    from rapidocr_onnxruntime import RapidOCR
    import cv2
    import rapidocr_onnxruntime as rapid
    cv2.setNumThreads(1)
    engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    outdir.mkdir()
    rows=[]
    for n,sample in enumerate(RUNS,1):
        for kind in TYPES:
            raw=create(sample,kind)
            stem=f"{n:02}-{kind}"
            (outdir/(stem+".pdf")).write_bytes(raw)
            start=perf_counter()
            txt=extract(pdf_words(raw))
            read_ms=perf_counter()
            img=raster(raw,2)
            pix_ms=perf_counter()
            page=extract(ocr_page(img,engine))
            detect_ms=perf_counter()
            regions=[key for key,s in txt.items() if not s]
            mixed={k:v or crop_text(img,BOX[k],engine) for k,v in txt.items()}
            end=perf_counter()
            row=dict(id=stem,truth=values(sample),text=txt,whole=page,regions=mixed,
                     crops=regions,ms=dict(zip(["text","render","whole_ocr","crop_ocr"],
                        (round((b-a)*1000,2) for a,b in ((start,read_ms),(read_ms,pix_ms),
                                                       (pix_ms,detect_ms),(detect_ms,end))))))
            rows.append(row)
            print(stem,mixed,flush=True)
    files=sorted((Path(rapid.__file__).parent/"models").glob("*.onnx"))
    versions={name:version(name) for name in
              ("reportlab","pypdfium2","pdfplumber","pdfminer.six","Pillow","rapidocr-onnxruntime",
               "opencv-python","onnxruntime","numpy")}
    return dict(versions=versions,models={f.name:sha256(f.read_bytes()).hexdigest() for f in files},rows=rows)


def repair(fields):
    # Post hoc fixed-template check; the raw result remains the main comparison.
    return {**fields,"speed":re.sub(r"^=([0-9]+)$", r"\1",fields["speed"])}


def report(data):
    rows=data["rows"]
    print(data["versions"])
    for method in ("text","whole","regions"):
        kinds=Counter()
        errors=Counter()
        exact=Counter()
        for row in rows:
            kind=row["id"].split("-")[1]
            truth=row["truth"]
            assert truth==values(RUNS[int(row["id"][:2])-1])
            off=[k for k,s in truth.items() if s!=row[method][k]]
            errors.update(off)
            kinds[kind]+=len(BOX)-len(off)
            exact[kind]+=int(not off)
        print(method,dict(kinds),sum(kinds.values()),"complete",dict(exact),sum(exact.values()),dict(errors))
    repaired=sum(r["truth"]==repair(r["whole"]) for r in rows)
    print("post hoc whole, complete",repaired,len(rows))
    print("crop calls",sum(len(r["crops"]) for r in rows))
    for m in ("text","whole","regions"):
        def ms(r):
            v=r["ms"]
            if m=="text":return v["text"]
            if m=="whole":return v["render"]+v["whole_ocr"]
            return v["text"]+int(bool(r["crops"]))*(v["render"]+v["crop_ocr"])
        print(m,"stage sum ms",round(sum(map(ms,rows)),2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pdfs",type=Path)
    args=parser.parse_args()
    if args.out:
        if args.out.exists() or not args.pdfs or args.pdfs.exists():
            parser.error("use a new --out file and --pdfs directory")
        results=test(args.pdfs)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(results,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        results=json.loads((ROOT/"docs/experiments/11-9/forms.json").read_text())
    report(results)
