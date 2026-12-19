"""Counterfactuals on local cart worksheets. No supplied pages, services or user data."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from eval_book_11_9 import (W, H, BOX, TYPES, RUNS, ROOT, create, raster, values,
                           crop_text, pdf_words, extract)

OUT = ROOT / "docs/experiments/11-9/perturb.json"
DELTAS = (-32, -16, -8, 0, 8, 16, 32)


def layer(pic, fields):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import ImageReader
    stream = BytesIO()
    doc = Canvas(stream, pagesize=(W, H), invariant=1)
    doc.drawImage(ImageReader(pic), 0, 0, W, H)
    # Mock a searchable scan from field centers only. Nothing written to disk.
    for name, (l,t,r,b) in BOX.items():
        doc.setFont("Helvetica", 12)
        doc.drawCentredString((l+r)/2, H-(t+b)/2-4, fields[name], mode=3)
    doc.save()
    return stream.getvalue()


def aligned(page, engine, dx=0, dy=0):
    return {k:crop_text(page, (l+dx, t+dy, r+dx, b+dy), engine)
            for k,(l,t,r,b) in BOX.items()}


def run():
    import cv2
    import rapidocr_onnxruntime as rapid
    import numpy as np
    from PIL import Image
    cv2.setNumThreads(1)
    engine = rapid.RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    models = {p.name: sha256(p.read_bytes()).hexdigest()
              for p in sorted((Path(rapid.__file__).parent/"models").glob("*.onnx"))}
    assert models == json.loads(OUT.with_name("forms.json").read_text())["models"]
    def gray(pic):
        return np.asarray(pic.convert("L"))
    anchor = gray(raster(create(RUNS[0],"text"),2))[76:150,60:560].copy()
    rows = []
    for i, sample in enumerate(RUNS):
        now, old = values(sample), values(RUNS[(i+1) % len(RUNS)])
        for kind in ("scan", "small"):
            img = raster(create(sample,kind),2)
            row = dict(id=sample[0], kind=kind, truth=now, shifted=[], pairs=[])
            for dy in DELTAS:
                page = Image.new("RGB", img.size, "white")
                page.paste(img,(0,2*dy))
                corr = cv2.matchTemplate(gray(page)[:240,:640],anchor,cv2.TM_CCOEFF_NORMED)
                x,y = cv2.minMaxLoc(corr)[3]
                guess = (round((x-60)/2),round((y-76)/2))
                row["shifted"].append(dict(dy=dy, guess=guess, fixed=aligned(page,engine),
                                           registered=aligned(page,engine,*guess)))
            for tag, fields in [("matching", now), ("one", {**now,"speed":old["speed"]}),
                                ("stale",old)]:
                pdf = layer(img,fields)
                parsed = extract(pdf_words(pdf))
                assert parsed == fields
                page = raster(pdf,2)
                row["pairs"].append(dict(tag=tag, text=parsed, pixels=aligned(page,engine),
                                        rgb=sha256(page.tobytes()).hexdigest()))
            rows.append(row)
            print(sample[0],kind,flush=True)
    return dict(models=models,rows=rows)


def report(data):
    rows = data["rows"]
    for i, row in enumerate(rows):
        assert row["truth"] == values(RUNS[i//2])
        assert len({p["rgb"] for p in row["pairs"]})==1
        assert all(p["pixels"]==row["pairs"][0]["pixels"] for p in row["pairs"])
    assert len(rows)==10
    for dy in DELTAS:
        pairs = [(r["truth"],s) for r in rows for s in r["shifted"] if s["dy"]==dy]
        assert len(pairs)==10
        print("offset",dy,"matched",sum(list(s["guess"])==[0,dy] for _,s in pairs),
              [(method,sum(g[k]==s[method][k] for g,s in pairs for k in BOX),
                sum(g==s[method] for g,s in pairs)) for method in ("fixed","registered")])
    for tag in ("matching","one","stale"):
        pairs = [(r["truth"],p) for r in rows for p in r["pairs"] if p["tag"]==tag]
        print(tag,"text / pixels",*[sum(g[k]==p[m][k] for g,p in pairs for k in BOX)
                                    for m in ("text","pixels")])
        for fields in (("speed",),tuple(BOX)):
            checks = [(p["text"][k]!=g[k], p["text"][k]!=p["pixels"][k]) for g,p in pairs for k in fields]
            print(len(fields),"changed, caught, false, missed",sum(c for c,d in checks),
                  sum(c and d for c,d in checks),sum(not c and d for c,d in checks),
                  sum(c and not d for c,d in checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists(): parser.error("choose a new file")
    data = run() if args.out else json.loads(OUT.read_text())
    report(data)
    if args.out:
        with args.out.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
