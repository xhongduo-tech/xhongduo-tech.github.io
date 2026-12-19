"""Open CLIP weights in ONNX format. Local evaluation and a small two-head training run.
Default report mode uses only the Python standard library and the bundled measurements.
"""
from hashlib import sha256,md5
from pathlib import Path
import argparse
import json
import os
import subprocess
import tempfile

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from train_book_11_1 import MD5,batches

BASE=Path(__file__).resolve().parents[1]/"docs/experiments"
HASH={
    "text_model_quantized.onnx":"73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "vision_model_quantized.onnx":"583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "tokenizer.json":"f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "preprocessor_config.json":"6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
}
NAMES="airplane automobile bird cat deer dog frog horse ship truck".split()
ZH="飞机 汽车 鸟 猫 鹿 狗 青蛙 马 轮船 卡车".split()
TEMPLATES=["a photo of {}.","a small photo of {}.","a blurry photo of {}."]
CAPTIONS=["Campus Textbooks blue","Campus Textbooks orange","Campus Comics orange",
          "Campus Comics blue","Harbor Textbooks orange","Harbor Textbooks blue",
          "Harbor Comics blue","Harbor Comics orange","Garden Textbooks blue",
          "Garden Textbooks orange","Garden Comics orange","Garden Comics blue"]


def prompts(template):
    return [template.format(("an " if n.startswith("a") else "a ")+n) for n in NAMES]


def unit(x):
    import numpy as np
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)


def make_models(root):
    from tokenizers import Tokenizer
    import onnxruntime as ort
    import numpy as np
    from PIL import Image
    for f,h in HASH.items():
        if sha256((root/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    def session(modality):
        return ort.InferenceSession(str(root/(modality+"_model_quantized.onnx")),options,
                                    providers=["CPUExecutionProvider"])
    vision=session("vision")
    language=session("text")
    cfg=json.loads((root/"preprocessor_config.json").read_text())
    tok=Tokenizer.from_file(str(root/"tokenizer.json"))
    mean=np.array(cfg["image_mean"],np.float32)
    sd=np.array(cfg["image_std"],np.float32)
    def encode_text(texts):
        # No padding. The exported text tower takes only input_ids.
        features=[]
        for text in texts:
            ids=tok.encode(text).ids
            assert len(ids)<=77 and ids[0]==49406 and ids[-1]==49407
            features.append(language.run(None,dict(input_ids=np.array([ids],np.int64)))[0][0])
        return unit(np.stack(features))
    def encode_images(images):
        vectors=[]
        for i in range(0,len(images),10):
            batch=[]
            for im in images[i:i+10]:
                assert im.width==im.height
                pix=np.array(im.convert("RGB").resize((224,224),Image.Resampling.BICUBIC),np.float32)
                batch.append(((pix/255-mean)/sd).transpose(2,0,1))
            x=np.stack(batch).copy()
            vectors.append(vision.run(None,dict(pixel_values=x))[0])
            if i%200==0:print("encoded",i+len(batch),flush=True)
        return unit(np.concatenate(vectors))
    return encode_text,encode_images


def records(path,test):
    import numpy as np
    from PIL import Image
    data=np.frombuffer(b"".join(batches(path,test)),np.uint8).reshape(-1,3073)
    ids=np.stack([np.where(data[:,0]==i)[0][:100] for i in range(10)],axis=1).reshape(-1)
    assert np.array_equal(data[ids,0],np.arange(1000)%10)
    return [Image.fromarray(im.copy()) for im in data[ids,1:].reshape(-1,3,32,32).transpose(0,2,3,1)],ids.tolist()


def result(scores):
    import numpy as np
    # Rows are interleaved in class order. Retain predictions and first ten full rows.
    pred=scores.argmax(-1)
    return dict(prediction="".join(map(str,pred)),first=scores[:10].round(6).tolist(),
                correct=int((pred==np.arange(len(pred))%10).sum()),
                means=scores.reshape(-1,10,10).mean(0).round(6).tolist())


def loss_grad(x,y,a,b):
    import numpy as np
    u=x@a
    v=y@b
    left,right=unit(u),unit(v)
    scores=10*left@right.T
    def side(z):
        p=np.exp(z-z.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        return -np.log(np.diag(p)).mean(),(p-np.eye(len(p)))/len(p)
    row,r=side(scores)
    col,c=side(scores.T)
    g=(r+c.T)*5
    def back(d,embedding,raw):
        return (d-embedding*(d*embedding).sum(1,keepdims=True))/np.linalg.norm(raw,axis=1,keepdims=True)
    return (row+col)/2,x.T@back(g@right,left,u),y.T@back(g.T@left,right,v)


def align(train,text):
    import numpy as np
    rng=np.random.default_rng(112)
    a=rng.standard_normal((512,64))/512**.5
    b=rng.standard_normal((512,64))/512**.5
    # Validate both paths of the symmetric gradient on a fixed batch before training.
    x=train[:10]
    _,ga,gb=loss_grad(x,text,a,b)
    for weight,gradient in [(a,ga),(b,gb)]:
        idx=np.unravel_index(np.abs(gradient).argmax(),weight.shape)
        old=weight[idx]
        weight[idx]=old+1e-5
        hi=loss_grad(x,text,a,b)[0]
        weight[idx]=old-1e-5
        lo=loss_grad(x,text,a,b)[0]
        weight[idx]=old
        np.testing.assert_allclose((hi-lo)/2e-5,gradient[idx],atol=1e-6)
    start=(a.copy(),b.copy())
    history=[]
    for _ in range(4):
        losses=[]
        for i in rng.permutation(100):
            # One image per class in each batch. Every text has exactly one partner.
            loss,da,db=loss_grad(train[10*i:10*i+10],text,a,b)
            losses.append(loss)
            a-=.05*da
            b-=.05*db
        history.append(float(np.mean(losses)))
    return start,(a,b),history


def run(archive,root):
    import numpy as np
    from importlib.metadata import version
    from PIL import Image
    assert md5(archive.read_bytes()).hexdigest()==MD5
    lang,vis=make_models(root)
    training,train_ids=records(archive,False)
    train=vis(training)
    text=lang(prompts(TEMPLATES[0]))
    initial,trained,history=align(train.astype(float),text.astype(float))
    test_images,test_ids=records(archive,True)
    test=vis(test_images)
    templates=[text]+[lang(prompts(t)) for t in TEMPLATES[1:]]
    classifiers={"names":lang(NAMES),"single":text,"small":templates[1],"blurry":templates[2],
                 "ensemble":unit(np.mean(templates,axis=0)),"chinese":lang(ZH)}
    rows={k:result(test@v.T) for k,v in classifiers.items()}
    for k,(a,b) in [("initial",initial),("trained",trained)]:
        rows[k]=result(unit(test@a)@unit(text@b).T)
    source=BASE/"10-14/returns.pdf"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm","-r","144","-png",str(source),str(Path(d)/"s")],check=True,timeout=60)
        pages=[Image.open(p).convert("RGB") for p in sorted(Path(d).glob("*.png"))]
    assert len(pages)==len(CAPTIONS)
    captions=[f"A {c} bar chart in a bookshop returns report." for c in CAPTIONS]
    matrix=vis(pages)@lang(captions).T
    return dict(versions={k:version(k) for k in ("numpy","onnxruntime","tokenizers","Pillow")},
                train_ids=train_ids,test_ids=test_ids,history=history,rows=rows,
                pdf=sha256(source.read_bytes()).hexdigest(),captions=captions,matrix=matrix.tolist())


def report(data):
    assert data["pdf"]==sha256((BASE/"10-14/returns.pdf").read_bytes()).hexdigest()
    for ids in (data["train_ids"],data["test_ids"]):
        assert len(ids)==len(set(ids))==1000
    print("training loss",data["history"])
    for key,row in data["rows"].items():
        pred=list(map(int,row["prediction"]))
        assert len(pred)==1000 and sum(i%10==k for i,k in enumerate(pred))==row["correct"]
        assert pred[:10]==[s.index(max(s)) for s in row["first"]]
        print(key,row["correct"],row["prediction"][:10])
    a=data["rows"]["single"]["prediction"]
    b=data["rows"]["ensemble"]["prediction"]
    print("ensemble fixed/lost",sum(x!=y and int(y)==j%10 for j,(x,y) in enumerate(zip(a,b))),
          sum(x!=y and int(x)==j%10 for j,(x,y) in enumerate(zip(a,b))))
    scores=data["matrix"]
    assert len(scores)==12 and all(len(r)==12 for r in scores)
    for label,table in [("image to text",scores),("text to image",zip(*scores))]:
        ranks=[sorted(range(12),key=lambda j:-r[j]).index(i)+1 for i,r in enumerate(table)]
        print(label,ranks,"top1",ranks.count(1),"top3",sum(i<=3 for i in ranks))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path)
    p.add_argument("--clip",type=Path)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    if opts.data:
        if not opts.clip or not opts.out or opts.out.exists():
            p.error("--clip directory and new --out path required")
        output=run(opts.data,opts.clip)
        with opts.out.open("x",encoding="utf-8") as f:
            json.dump(output,f,indent=2)
            f.write("\n")
    else:
        output=json.loads((BASE/"11-2/metrics.json").read_text())
    report(output)
