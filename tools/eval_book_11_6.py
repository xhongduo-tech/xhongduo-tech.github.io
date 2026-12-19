"""Whisper transcription, seven local Piper pairs and a local-only listening sheet."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import io
import json
from pathlib import Path
import random
import re
import time

BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-6"
SENTENCES=[
    "Please return the blue book on Friday.",
    "The library closes at six.",
    "Are you looking for a map?",
    "I ordered thirteen books, not thirty.",
    "Put the first box on the left.",
    "Did you say Tuesday or Thursday?",
    "We have two copies of the new edition."
]
FILES={
    "fw/model.bin":"1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
    "pv/en_US-ljspeech-medium.onnx":"6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22",
    "pv/en_US-ljspeech-medium.onnx.json":"141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860",
    "ls/validation-00000-of-00001.parquet":"4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603",
}


def words(text):
    return re.findall("[a-z0-9]+",text.lower().replace("’","").replace("'",""))


def edits(ref,hyp):
    # Entries hold (total, substitutions, deletions, insertions).
    # Stable tie order: diagonal, deletion, insertion.
    def add(data,k):
        out=list(data)
        out[0]+=1
        out[k]+=1
        return tuple(out)
    old=[(j,0,0,j) for j in range(len(hyp)+1)]
    for i,a in enumerate(ref):
        new=[(i+1,0,i+1,0)]
        for j,b in enumerate(hyp):
            choices=[old[j] if a==b else add(old[j],1),add(old[j+1],2),add(new[-1],3)]
            new.append(min(choices,key=lambda x:x[0]))
        old=new
    return list(old[-1])


def score(ref,hyp):
    r,h=words(ref),words(hyp)
    return dict(ref=len(r),hyp=len(h),edits=edits(r,h))


def summarize(rows):
    n=sum(r["ref"] for r in rows)
    changes=[sum(r["edits"][i] for r in rows) for i in range(4)]
    assert sum(changes[1:])==changes[0]
    assert n+changes[3]-changes[2]==sum(r["hyp"] for r in rows)
    return n,changes,round(100*changes[0]/n,2)


def sheet(path,records):
    # No uploads, cookies or outside scripts. One score per anonymous clip.
    order=list(range(len(records)))
    random.Random(116).shuffle(order)
    markup=[]
    for slot,j in enumerate(order):
        item=records[j]
        title=f"试听 {slot+1:02d}"
        markup.append(f'<section><label>{title} <audio controls preload="none" src="{slot+1:02d}.wav"></audio>'
                      '<select aria-label="'+title+'自然度"><option value="">未评分</option>'+
                      ''.join(f"<option>{k}</option>" for k in range(1,6))+'</select></label></section>')
        item["slot"]=slot+1
    key=[r["slot"] for r in records if r["scale"]==1]
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>书店合成语音试听</title>
<style>body{max-width:42em;margin:2em auto;padding:0 1em;font:17px/1.65 system-ui;color:#242e39;background:#faf9f6}
section{border-bottom:1px solid #ddd;padding:.5em 0}label{display:flex;flex-wrap:wrap;align-items:center;gap:12px}
audio{max-width:100%}select,button{font:inherit;padding:.3em;border:1px solid #687c83;border-radius:.25em}
button{margin-top:1em;background:#163f46;color:white;padding:.4em 1em}</style>
<h1>书店合成语音试听</h1><p>先调低音量。请按顺序逐段播放，只评价自然程度。1 很差，2 较差，3 一般，4 良好，5 优秀。允许重听。评分只在本页计算，关闭后清除。</p>
"""+"".join(markup)+"""<button id="show">评分后揭晓两种语速</button><p id="result" aria-live="polite"></p>
<script>const normal=new Set("""+json.dumps(key)+""")
document.querySelector('#show').onclick=()=>{
 const scores=[...document.querySelectorAll('select')].map(e=>Number(e.value))
 const p=document.querySelector('#result')
 if(scores.includes(0)){p.textContent='还有片段未评分。';return}
 let a=0,b=0
 scores.forEach((s,i)=>{if(normal.has(i+1))a+=s;else b+=s})
 p.textContent='本次个人平均分。常速 '+(a/7).toFixed(2)+'，短时长 '+(b/7).toFixed(2)+'。两者相差 '+((a-b)/7).toFixed(2)+' 分。只代表本次个人试听。'
}</script></html>"""
    (path/"listen.html").write_text(html,encoding="utf-8")


def run(root,out):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from faster_whisper import WhisperModel
    from piper_tts import PiperVoice,SynthesisConfig
    from scipy.signal import resample_poly
    for name,digest in FILES.items():
        if sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    rec=WhisperModel(str(root/"fw"),device="cpu",cpu_threads=2,compute_type="float32",local_files_only=True)

    def predict(y):
        start=time.perf_counter()
        seg,_=rec.transcribe(y,language="en",beam_size=1,temperature=0,
                             condition_on_previous_text=False,vad_filter=False)
        hyp="".join(r.text for r in seg).strip()
        return hyp,round(time.perf_counter()-start,5)

    corpus=pq.read_table(root/"ls/validation-00000-of-00001.parquet").to_pylist()
    noise=np.random.default_rng(116)
    rows=[]
    for row in corpus:
        x,sr=sf.read(io.BytesIO(row["audio"]["bytes"]),dtype="float32")
        assert sr==16000 and x.ndim==1
        white=noise.standard_normal(len(x)).astype(np.float32)
        white*=np.linalg.norm(x)/np.linalg.norm(white)/10**(10/20)
        result=dict(id=row["id"],samples=len(x),speaker=row["speaker_id"])
        for name,y in [("clean",x),("noise",x+white)]:
            y=y/max(1,float(abs(y).max()))
            hyp,elapsed=predict(y)
            result[name]=dict(**score(row["text"],hyp),seconds=elapsed)
        rows.append(result)
        if len(rows)%10==0:print(len(rows),flush=True)
    pv=PiperVoice.load(root/"pv/en_US-ljspeech-medium.onnx")
    audio=[]
    pairs=[]
    for sentence in SENTENCES:
        for scale in (1.,.72):
            cfg=SynthesisConfig(noise_scale=0.,noise_w_scale=0.,length_scale=scale)
            chunks=list(pv.synthesize(sentence,syn_config=cfg))
            assert all(c.sample_rate==22050 for c in chunks)
            y=np.concatenate([c.audio_float_array for c in chunks])
            # Match peak levels. Quantize before evaluating the exact audition signal.
            pcm=np.rint(y/max(abs(y).max(),1e-6)*24000).astype(np.int16)
            audio.append(pcm)
            test=resample_poly(pcm.astype(np.float32)/32768,320,441)
            hyp,_=predict(test)
            pairs.append(dict(text=sentence,scale=scale,samples=len(y),heard=hyp,
                              **score(sentence,hyp),pcm_digest=sha256(pcm.tobytes()).hexdigest()))
    sheet(out,pairs)
    for item,pcm in zip(pairs,audio):
        sf.write(out/f"{item['slot']:02d}.wav",pcm,22050,subtype="PCM_16")
    pkgs=["numpy","scipy","onnxruntime","faster-whisper","piper-tts","soundfile","pyarrow",
          "av","tokenizers","ctranslate2"]
    return dict(versions={pkg:version(pkg) for pkg in pkgs},asr=rows,tts=pairs)


def report(data):
    a=data["asr"]
    print(data["versions"])
    print(len(a),len(set(item["speaker"] for item in a)),sum(r["samples"] for r in a)/16000)
    assert len(set(r["id"] for r in a))==len(a)==73
    for mode in ["clean","noise"]:
        print(mode,summarize([r[mode] for r in a]),sum(r[mode]["seconds"] for r in a))
    t=data["tts"]
    assert sorted(r["slot"] for r in t)==list(range(1,15))
    for r in t:
        assert score(r["text"],r["heard"])["edits"]==r["edits"]
    for scale in [1,.72]:
        selected=[r for r in t if r["scale"]==scale]
        assert [r["text"] for r in selected]==SENTENCES
        print(scale,summarize(selected),sum(r["samples"] for r in selected)/22050)
    for r in t:
        print(r["slot"],r["scale"],round(r["samples"]/22050,2),r["heard"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.root or args.out:
        if not args.root or not args.out:parser.error("use --root and --out together")
        args.out.mkdir(parents=True,exist_ok=False)
        data=run(args.root,args.out)
        (args.out/"metrics.json").write_text(json.dumps(data,indent=2)+"\n")
    else:data=json.loads((BASE/"metrics.json").read_text())
    report(data)
