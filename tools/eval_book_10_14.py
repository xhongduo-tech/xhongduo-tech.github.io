"""Three retrieval routes + ablations on twelve synthetic PDF pages.
Default: offline audit from the recorded rows. --run DIR --out NEW.json loads
only local models, reaches only llama.cpp at 127.0.0.1:18429, and runs pdftoppm.
"""
import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import log2
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

for name in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments/10-14"
PDF = ROOT/"returns.pdf"
CHECKS = {
    "mini/tokenizer.json":"da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "mini/model_quantized.onnx":"afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    "vision/model_v2.onnx":"c944f19c42189b490994229811a26a4f9f4a9e8b1cf6c143311055e76a311a4d",
    "vision/tokenizer.json":"948b2ac5b46b1890f2fa4c43f41add4a6c04432e9cf529d788d1d7b10a3dea00",
    "eng.traineddata":"7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
}
# Human-readable answer sheet. Never supplied to retrievers or page reader.
# Each row: query terms, page number, Monday returns, Friday damaged.
KEY = [
  ("Campus Textbooks blue",1,14,2), ("Campus Textbooks orange",2,21,3),
  ("Campus Comics orange",3,17,4), ("Campus Comics blue",4,12,1),
  ("Harbor Textbooks orange",5,11,8), ("Harbor Textbooks blue",6,24,5),
  ("Harbor Comics blue",7,27,6), ("Harbor Comics orange",8,15,2),
  ("Garden Textbooks blue",9,22,4), ("Garden Textbooks orange",10,19,7),
  ("Garden Comics orange",11,28,1), ("Garden Comics blue",12,16,3),
]
ROUTES=("text","vision","pooled","agent","intent","color")


def questions():
    for subject,page,mon,damaged in KEY:
        for kind,stem,answer in (
            ("bar","how many copies were returned on Monday?",mon),
            ("cell","how many copies were damaged on Friday?",damaged),
        ):
            yield subject+" chart: "+stem,kind,page,answer


def elapsed(start):
    return (perf_counter_ns()-start)//1000


def act(q,seen,extract):
    text = (f"Question: {q}\nThe current page has {seen} bars. "
            "If the bar color matches the question, select read. Otherwise select blue "
            "or orange to search again for that requested color. Reply with JSON.")
    choices = ["read","blue","orange"]
    if extract:
        text = ("Which bar color does this question ask for? Ignore the counts. "
                "Choose blue or orange in JSON.\nQuestion: "+q)
        choices = ["blue","orange"]
    schema = dict(type="object",properties={"action":dict(type="string",enum=choices)},
                  required=["action"],additionalProperties=False)
    body = dict(model="book-helper",temperature=0,seed=0,max_completion_tokens=40,
                messages=[dict(role="user",content=text)],
                response_format=dict(type="json_schema",
                                     json_schema=dict(name="move",strict=True,schema=schema)))
    conn = HTTPConnection("127.0.0.1",18429,timeout=30)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
        resp=conn.getresponse()
        if resp.status!=200:
            raise RuntimeError(resp.status)
        data=json.load(resp)
    finally:
        conn.close()
    reply=data["choices"][0]
    assert reply["finish_reason"]=="stop"
    action=json.loads(reply["message"]["content"])["action"]
    assert action in choices
    return dict(seen=seen,action=action,prompt=data["usage"]["prompt_tokens"],
                output=data["usage"]["completion_tokens"])


def session(file):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    return ort.InferenceSession(str(file),opts,providers=["CPUExecutionProvider"])


def make_text(root):
    import numpy as np
    from tokenizers import Tokenizer
    engine=session(root/"mini/model_quantized.onnx")
    tok=Tokenizer.from_file(str(root/"mini/tokenizer.json"))
    def embed(text):
        item=tok.encode(text)
        feed={key:np.array([values],np.int64) for key,values in
              [("input_ids",item.ids),("attention_mask",item.attention_mask),
               ("token_type_ids",item.type_ids)]}
        out=engine.run(None,feed)[0][0][np.array(item.attention_mask,dtype=bool)].mean(0)
        return out/np.linalg.norm(out)
    return embed


def make_vision(root):
    import numpy as np
    from PIL import Image
    from tokenizers import Tokenizer
    engine=session(root/"vision/model_v2.onnx")
    tok=Tokenizer.from_file(str(root/"vision/tokenizer.json"))
    tok.no_padding()
    image_seq="<fake_token_around_image><global-img>"+"<image>"*64+"<fake_token_around_image>"
    prefix="<|begin_of_text|>User:"+image_seq+"Describe the image.<end_of_utterance>\nAssistant:"
    def embed(item):
        if isinstance(item,str):
            enc=tok.encode(item+"<end_of_utterance>"*10)
            px=np.zeros((1,1,3,512,512),np.float32)
        else:
            enc=tok.encode(prefix)
            assert enc.ids.count(50407)==64
            arr=np.array(item.resize((512,512),Image.Resampling.LANCZOS),np.float32)
            px=(arr/127.5-1).transpose(2,0,1)[None,None].copy()
        feed=dict(input_ids=np.array([enc.ids],np.int64),
                  attention_mask=np.array([enc.attention_mask],np.int64),
                  pixel_values=px)
        v=engine.run(None,feed)[0].reshape(-1,128)
        assert len(v)==len(enc.ids) and np.isfinite(v).all()
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    return embed


def hue(im):
    red,_,blue=im.getpixel((300,380))
    return "blue" if blue>red else "orange"


def read(im,kind,ocr):
    # Same fixed layout reader for all routes. No gold or text layer input.
    if kind=="bar":
        span=0
        for x in range(264,925):
            red,_,blue=im.getpixel((x,380))
            if abs(red-blue)<60:
                break
            span+=1
        return round(span/22)
    ocr.SetImage(im.crop((454,761,570,844)))
    value=ocr.GetUTF8Text().strip()
    return int(value) if value.isdigit() else None


def run(root):
    from importlib.metadata import version
    import numpy as np
    from PIL import Image
    import tesserocr
    for name,expected in CHECKS.items():
        h=sha256()
        with (root/name).open("rb") as f:
            for buf in iter(lambda:f.read(2**20),b""):
                h.update(buf)
        if h.hexdigest()!=expected:
            raise ValueError(name)
    record={"pdf":sha256(PDF.read_bytes()).hexdigest(),"versions":{k:version(k) for k in
            ("numpy","onnxruntime","tokenizers","tesserocr","pillow")}}
    record["versions"]["tesseract"]=tesserocr.tesseract_version().splitlines()[0]
    start=perf_counter_ns()
    with TemporaryDirectory() as cache:
        subprocess.run(["pdftoppm","-png","-r","144",str(PDF),str(Path(cache)/"scan")],
                       check=True,timeout=60)
        pages=[Image.open(p).convert("RGB") for p in sorted(Path(cache).glob("*.png"))]
    assert len(pages)==12 and all(im.size==(1024,1024) for im in pages)
    record["render_us"]=elapsed(start)
    embed=make_text(root)
    vision=make_vision(root)
    with tesserocr.PyTessBaseAPI(path=str(root),lang="eng") as api:
        start=perf_counter_ns()
        text=[]
        for im in pages:
            api.SetImage(im)
            text.append(" ".join(api.GetUTF8Text().split()))
        docs=np.stack([embed(t) for t in text])
        record["text_index_us"]=elapsed(start)
    record["ocr"]=text
    start=perf_counter_ns()
    colors=[hue(p) for p in pages]
    record["colors_us"]=elapsed(start)
    record["colors"]=colors
    start=perf_counter_ns()
    images=np.stack([vision(p) for p in pages])
    record["visual_index_us"]=elapsed(start)
    def pooled(x):
        out=x.mean(-2)
        return out/np.maximum(np.linalg.norm(out,axis=-1,keepdims=True),1e-8)
    start=perf_counter_ns()
    compressed=pooled(images)
    record["pool_us"]=elapsed(start)
    record["arrays"]={name:dict(shape=list(z.shape),bytes=z.nbytes)
                      for name,z in [("text",docs),("vision",images),("pooled",compressed)]}
    def order(scores):
        return sorted(range(len(scores)),key=lambda j:-float(scores[j]))
    def rerank(v,candidates):
        return sorted(candidates,key=lambda j:-float((v@images[j].T).max(axis=1).sum()))
    rows=[]
    with tesserocr.PyTessBaseAPI(path=str(root),lang="eng",psm=tesserocr.PSM.SINGLE_CHAR) as cell:
        cell.SetVariable("tessedit_char_whitelist","0123456789")
        for q,kind,_,_ in questions():
            row=dict(q=q,kind=kind,routes={})
            for route in ROUTES:
                start=perf_counter_ns()
                if route in ("vision","pooled"):
                    v=vision(q)
                    candidates=order(compressed@pooled(v))[:6] if route=="pooled" else range(len(pages))
                    ranking=rerank(v,candidates)
                else:
                    ranking=order(docs@embed(q))
                    if route in ("agent","intent"):
                        step=act(q,colors[ranking[0]],route=="intent")
                        row[route]=step
                        retry=step["action"]!=("read" if route=="agent" else step["seen"])
                        step["retry"]=retry
                        if retry:
                            ranking=[j for j in ranking if colors[j]==step["action"]]
                    if route=="color":
                        wanted=next(c for c in ("blue","orange") if c in q.split())
                        ranking=[j for j in ranking if colors[j]==wanted]
                search_us=elapsed(start)
                before=perf_counter_ns()
                value=read(pages[ranking[0]],kind,cell)
                row["routes"][route]=dict(rank=[j+1 for j in ranking],answer=value,
                                           search_us=search_us,read_us=elapsed(before))
            rows.append(row)
            print(q,[a["rank"][0] for a in row["routes"].values()],row["agent"]["action"],row["intent"]["action"],flush=True)
    record["rows"]=rows
    return record


def report(data):
    assert data["pdf"]==sha256(PDF.read_bytes()).hexdigest()
    print(data["versions"],data["arrays"])
    print("index/us",data["render_us"],data["text_index_us"],data["colors_us"],
          data["visual_index_us"],data["pool_us"])
    rows=data["rows"]
    assert len(data["ocr"])==len(data["colors"])==len(KEY)
    for route in ROUTES:
        hit=top3=right=both=graph=faithful=0
        ndcg=0
        times=[]
        for (q,kind,page,gold),row in zip(questions(),rows,strict=True):
            assert q==row["q"] and kind==row["kind"]
            text=row["routes"]["text"]["rank"]
            if route in ("agent","intent"):
                dec=row[route]
                options=("blue","orange") if route=="intent" else ("read","orange","blue")
                assert dec["seen"]==data["colors"][text[0]-1] and dec["action"] in options
                assert dec["retry"]==(dec["action"]!=("read" if route=="agent" else dec["seen"]))
                c=dec["action"]
                assert row["routes"][route]["rank"]==[j for j in text if not dec["retry"] or data["colors"][j-1]==c]
            if route=="color":
                assert row["routes"][route]["rank"]==[j for j in text if data["colors"][j-1]==q.split()[2]]
            r=row["routes"][route]
            rank=r["rank"]
            assert len(rank)==len(set(rank)) and set(rank)<=set(range(1,13))
            assert len(rank)==(12 if route in ("vision","text") or
                               (route in ("agent","intent") and not dec["retry"]) else 6)
            same=rank[0]==page
            ok=r["answer"]==gold
            faithful+=r["answer"]==KEY[rank[0]-1][2 if kind=="bar" else 3]
            hit+=same
            right+=ok
            both+=same and ok
            graph+=kind=="bar" and ok
            if page in rank[:3]:
                top3+=1
                ndcg+=1/log2(rank.index(page)+2)
            times.append(r["search_us"]+r["read_us"])
        print(route,"top1",hit,"top3",top3,"ndcg3",round(ndcg/len(rows),4),
              "correct",right,"bar",graph,"pair",both,"matches_page",faithful,"p50/us",median(times),"total/us",sum(times))
    # Post-hoc page-selection diagnosis only. Do not treat as another independently tested route.
    inspected=0
    for row,(_,_,gold,_) in zip(rows,questions(),strict=True):
        top=row["routes"]["vision"]["rank"][:2]
        matches=[p for p in top if data["colors"][p-1]==row["q"].split()[2]]
        inspected+=matches==[gold]
    print("post-hoc: unique correct page by color within visual top two",inspected)
    for route in ("agent","intent"):
        improved=lost=0
        for row,(_,_,page,_) in zip(rows,questions(),strict=True):
            before=row["routes"]["text"]["rank"][0]==page
            after=row["routes"][route]["rank"][0]==page
            improved += after and not before
            lost += before and not after
        print(route,"fixed/lost",improved,lost,"in/out",*(sum(r[route][k] for r in rows) for k in ("prompt","output")),
              "extra",sum(r[route]["retry"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    if opts.run:
        if opts.out is None or opts.out.exists():
            p.error("pass --out with a new filename")
        data=run(opts.run.resolve())
        report(data)
        with opts.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        report(json.loads((ROOT/"cpu.json").read_text()))
