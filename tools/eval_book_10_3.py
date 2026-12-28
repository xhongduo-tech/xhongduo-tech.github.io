"""第 10.3 章实验，默认复算课堂记录。可分开生成向量、检索和本机问答。"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs/experiments/10-3/cpu.json"
BGE = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
CHECK = {"model_quantized.onnx":"15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
         "tokenizer.json":"48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"}
REGIONS = [x+y+"区" for x in "青白金碧红紫新东南西" for y in "松竹柳泉石"]
SHOPS = ["校内店","总店","南门店","湖畔店","车站店","西街店","书院店","港口店","东门店","公园店"]
GOODS = ["教材","套装","进口书","期刊","绘本"]
ALIASES = ["课本","成套的书","海外版图书","杂志","图画书"]
HOURS = [24,48,72,96,120,144]
URL = "http://127.0.0.1:18429/v1/chat/completions"


@dataclass(frozen=True)
class Passage:
    region: str
    shop: str
    goods: str
    revision: int
    part: int
    text: str
    hours: int | None

    @property
    def title(self):
        return self.region + self.shop + " " + self.goods + " 第" + str(self.revision) + "版"


def corpus():
    blocks = []
    for i,region in enumerate(REGIONS):
        for j,shop in enumerate(SHOPS):
            for k,goods in enumerate(GOODS):
                for version in range(1,5):
                    hours = HOURS[(i*5+j+3*k+version-4)%6]
                    header = (region,shop,goods,version)
                    blocks.append(Passage(*header,1,"领取时出示订单号，核对书名与版次。",None))
                    blocks.append(Passage(*header,2,f"闭店后保留{hours}小时，逾期解除锁定。",hours))
    assert len(blocks)==20000
    return blocks


def key(idx):
    return f"D{idx//2+1:05d}.{idx%2+1}"


def questions():
    # 独立指定所属地区、门店和书类。标准答案按发布表查，检索器只读问题原文。
    for i in range(48):
        j = (i*3)%10 if i!=1 else 1
        area = REGIONS[i] if i<40 else "星河区"
        if i==1:
            area = REGIONS[0]
        topic = (i//2)%5
        site, goods = SHOPS[j], GOODS[topic]
        label = goods if i%4<2 else ALIASES[topic]
        suffix = "闭店后保留几小时？" if (i//4)%2==0 else "打烊了，还能替我留多久？"
        q = f"{area}{site}的{label}，{suffix}"
        yield q,(area,site,goods)


def prepare_model(target):
    target.mkdir(parents=True,exist_ok=True)
    for name,digest in CHECK.items():
        file = target/name
        if not file.exists():
            tail = "onnx/"+name if name.endswith(".onnx") else name
            url = f"https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{BGE}/{tail}"
            with urlopen(url,timeout=180) as r:
                data = r.read()
            if sha256(data).hexdigest()!=digest:
                raise ValueError("下载校验失败 "+name)
            file.write_bytes(data)
        if sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError("本地文件校验失败 "+name)


def embed(work):
    import numpy as np
    import onnxruntime as ort
    import tokenizers
    folder = work/"bge"
    prepare_model(folder)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    model = ort.InferenceSession(str(folder/"model_quantized.onnx"),opt,
                                 providers=["CPUExecutionProvider"])
    tok = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.enable_padding(pad_id=0,pad_token="[PAD]")
    blocks = corpus()
    texts = [p.title+" "+p.text for p in blocks]
    texts.extend(q for q,_ in questions())
    digest = sha256("\n".join(texts).encode()).hexdigest()
    vectors = []
    start = perf_counter()
    for off in range(0,len(texts),32):
        batch = tok.encode_batch(texts[off:off+32])
        feeds = {key:np.array([getattr(t,field) for t in batch],dtype=np.int64)
                 for key,field in [("input_ids","ids"),("attention_mask","attention_mask"),
                                   ("token_type_ids","type_ids")]}
        out = model.run(None,feeds)[0][:,0,:].copy()
        out /= np.linalg.norm(out,axis=1,keepdims=True)
        vectors.append(out)
        if off%2048==0:
            print(off,round(perf_counter()-start,2),flush=True)
    result = np.vstack(vectors)
    assert result.shape==(20048,512) and np.isfinite(result).all()
    np.save(work/"rag-vectors.npy",result)
    info = dict(model=BGE,rows=len(result),text_digest=digest,
                numpy=np.__version__,onnxruntime=ort.__version__,tokenizers=tokenizers.__version__,
                elapsed_s=round(perf_counter()-start,2))
    (work/"rag-vectors.json").write_text(json.dumps(info))
    print(info,flush=True)


def terms(text):
    # 对完整字符串做重叠二元切分，标点和空格也保留，查询词项只计一遍。
    return [text[i:i+2] for i in range(len(text)-1)]


def sparse_index(docs):
    postings = defaultdict(list)
    lengths = []
    for i,doc in enumerate(docs):
        freq = Counter(terms(doc))
        lengths.append(sum(freq.values()))
        for token,n in freq.items():
            postings[token].append((i,n))
    avg = sum(lengths)/len(docs)
    def score(query):
        import numpy as np
        out = np.zeros(len(docs))
        for term in dict.fromkeys(terms(query)):
            rows = postings[term]
            df = len(rows)
            idf = math.log(1+(len(docs)-df+.5)/(df+.5))
            for i,n in rows:
                norm = .25+.75*lengths[i]/avg
                out[i] += idf*n*2.2/(n+1.2*norm)
        return out
    return score


def resolve(query):
    # 仅根据可见的查询做实体归一。未知地区保留原文，不匹配为任何已知店铺。
    region = query.partition("区")[0]+"区"
    shop = next((name for name in SHOPS if name in query),None)
    goods = next((a for a,b in zip(GOODS,ALIASES) if a in query or b in query),None)
    return region,shop,goods


def match(block,entities):
    return (block.region,block.shop,block.goods)==entities and block.revision==4 and block.part==2


def rank(query,dense,score,body_score,blocks,active):
    import numpy as np
    def top(values,ids):
        return ids[np.argsort(-values[ids],kind="stable")[:20]].tolist()
    bm = score(query)
    sparse = top(bm,active)
    vector = top(dense,active)
    total = Counter()
    for ids in (sparse,vector):
        for j,idx in enumerate(ids,1):
            total[idx] += 1/(60+j)
    fusion = sorted(total,key=lambda idx:(-total[idx],idx))[:20]
    region,shop,goods = resolve(query)
    def bonus(idx):
        p = blocks[idx]
        return (p.region==region)+(p.shop==shop)+(p.goods==goods)+(p.part==2)
    return {"body":top(body_score(query),active), "all_bm":top(bm,np.arange(len(bm))),
            "bm":sparse, "dense":vector, "fusion":fusion,
            "rerank":sorted(fusion,key=bonus,reverse=True)}


def search(work):
    import numpy as np
    vectors = np.load(work/"rag-vectors.npy")
    meta = json.loads((work/"rag-vectors.json").read_text())
    blocks = corpus()
    titles = [p.title+" "+p.text for p in blocks]
    assert sha256("\n".join(titles+[q for q,_ in questions()]).encode()).hexdigest()==meta["text_digest"]
    score = sparse_index(titles)
    body_score = sparse_index([p.text for p in blocks])
    active = np.array([i for i,p in enumerate(blocks) if p.revision==4])
    rows = []
    for n,(question,entities) in enumerate(questions()):
        gold = [idx for idx,p in enumerate(blocks) if match(p,entities)]
        assert len(gold)==(1 if n<40 else 0)
        ranking = rank(question,vectors[:len(blocks)]@vectors[len(blocks)+n],
                       score,body_score,blocks,active)
        rows.append(dict(question=question,gold=gold[0] if gold else None,ranking=ranking))
    return dict(embedding=meta,rows=rows)


def show_retrieval(rows):
    valid = [r for r in rows if r["gold"] is not None]
    for method in valid[0]["ranking"]:
        positions = [next((i for i,j in enumerate(r["ranking"][method],1) if j==r["gold"]),None)
                     for r in valid]
        print(method, "1、3、20 名命中", *(sum(x is not None and x<=k for x in positions) for k in [1,3,20]),
              "MRR@20",round(sum(1/x for x in positions if x)/len(valid),4),
              "nDCG@20",round(sum(1/math.log2(x+1) for x in positions if x)/len(valid),4))
    for i in (0,1,2,7,40):
        row = rows[i]
        print(row["question"], "目标", key(row["gold"]) if row["gold"] is not None else "无",
              "前3", [key(j) for j in row["ranking"]["rerank"][:3]])


def generate(q,ids,blocks):
    lines = [f"{i}. {blocks[j].title} {blocks[j].text}" for i,j in enumerate(ids,1)]
    prompt = ("只按下列条款作答。地区、门店、书类必须同时匹配，课本即教材，"
              "成套的书即套装，海外版图书即进口书，杂志即期刊，图画书即绘本。"
              "输出JSON。source填证据序号，hours填小时数。没有匹配条款时两个值都填0。\n"
              +"\n".join(lines)+"\n问题："+q)
    schema = {"type":"object","properties":{"source":{"type":"integer","enum":[0,1,2,3]},
              "hours":{"type":"integer","enum":[0]+HOURS}},
              "required":["source","hours"],"additionalProperties":False}
    body = dict(model="book-helper",messages=[{"role":"user","content":prompt}],
                max_completion_tokens=60,temperature=0,seed=0,
                response_format=dict(type="json_schema",
                    json_schema={"name":"policy","strict":True,"schema":schema}))
    request = Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"})
    start = perf_counter()
    with urlopen(request,timeout=60) as stream:
        response = json.load(stream)
    item = response["choices"][0]
    assert item["finish_reason"]=="stop"
    return dict(output=json.loads(item["message"]["content"]),
                tokens=response["usage"]["total_tokens"],ms=round((perf_counter()-start)*1000,2))


def ask(data):
    blocks = corpus()
    for method in ("bm","dense","fusion","rerank","guard"):
        for row in data["rows"]:
            answers = row.setdefault("answers",{})
            if method=="guard":
                # 先按查询核实适用范围，无证据即停止。匹配时只交这一条。
                entities = resolve(row["question"])
                ids = [i for i in row["ranking"]["rerank"][:3] if match(blocks[i],entities)]
            else:
                ids = row["ranking"][method][:3]
            if ids:
                reply = generate(row["question"],ids,blocks)
            else:
                reply = dict(output={"source":0,"hours":0},tokens=0,ms=None)
            answers[method] = dict(ids=ids,**reply)
        print("完成",method,flush=True)


def show_generation(rows):
    blocks = corpus()
    def support(answer):
        s = answer["output"]["source"]
        return answer["ids"][s-1] if 1<=s<=len(answer["ids"]) else None
    for method in rows[0]["answers"]:
        c = Counter()
        elapsed = []
        precision = []
        for row in rows:
            gold = row["gold"]
            answer = row["answers"][method]
            c["calls"] += answer["ms"] is not None
            if answer["ms"] is not None:
                elapsed.append(answer["ms"])
            c["tokens"] += answer["tokens"]
            c["slots"] += len(answer["ids"])
            c["context"] += gold in answer["ids"]
            if gold is not None:
                precision.append(1/(1+answer["ids"].index(gold)) if gold in answer["ids"] else 0)
            cited = support(answer)
            out = answer["output"]
            c["assertions"] += out["hours"]>0
            c["text"] += cited is not None and out["hours"]==blocks[cited].hours
            if gold is None:
                c["refused"] += out=={"source":0,"hours":0}
                c["unsupported_number"] += out["hours"]>0
            else:
                numeric = out["hours"]==blocks[gold].hours
                c["number"] += numeric
                c["with_source"] += numeric and cited==gold
        if elapsed:
            c["median_ms"] = median(elapsed)
            c["p95_ms"] = sorted(elapsed)[math.ceil(.95*len(elapsed))-1]
        c["rank_precision"] = round(sum(precision)/len(precision),4)
        c["supported_answer_fraction"] = round(c["with_source"]/c["assertions"],4) if c["assertions"] else None
        print(method, dict(c))
    direct = Counter()
    for row in rows:
        ids = row["answers"]["guard"]["ids"]
        # 直接从唯一匹配的原文提取小时数，不访问答案表决定输出。
        if len(ids)==1:
            p = blocks[ids[0]]
            hours = int(p.text.split("保留")[1].split("小时")[0])
            gold = row["gold"]
            direct["right"] += ids[0]==gold and hours==blocks[gold].hours
        else:
            direct["refused"] += row["gold"] is None
    print("直接抽取",dict(direct))


def paired(rows):
    """从已经保存的两路前二十名重排，不生成新答卷。"""
    blocks = corpus()
    labeled = [(i,r) for i,r in enumerate(rows,1) if r["gold"] is not None]
    for depth in (1,2,3,5,10,20):
        slots = 0
        ranks = {}
        for i,r in labeled:
            scores = Counter()
            for method in ("bm","dense"):
                for j,idx in enumerate(r["ranking"][method][:depth],1):
                    scores[idx] += 1/(60+j)
            slots += len(scores)
            ids = sorted(scores,key=lambda idx:(-scores[idx],idx))
            if depth==20:
                assert ids[:20]==r["ranking"]["fusion"]
            if r["gold"] in ids:
                ranks[i] = ids.index(r["gold"])+1
        print("每路",depth,"去重合计",slots,"入池",len(ranks),
              "前三",sum(v<=3 for v in ranks.values()),"第四题",ranks.get(4,"未入池"))
    hits = {}
    for method in ("fusion","rerank","guard"):
        hits[method] = set()
        for i,r in labeled:
            a = r["answers"][method]
            s = a["output"]["source"]
            if (1<=s<=len(a["ids"]) and a["ids"][s-1]==r["gold"]
                    and a["output"]["hours"]==blocks[r["gold"]].hours):
                hits[method].add(i)
    for method in ("rerank","guard"):
        print("相对融合",method,"新增",sorted(hits[method]-hits["fusion"]),
              "丢失",sorted(hits["fusion"]-hits[method]))


def summarize(result):
    show_retrieval(result["rows"])
    show_generation(result["rows"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,help="向量与模型的暂存路径")
    parser.add_argument("--run",type=Path,help="指定新的 JSON 记录路径，需有本机问答服务")
    parser.add_argument("--paired",action="store_true",help="按存档比较候选深度与逐题得失")
    args = parser.parse_args()
    if args.paired:
        if args.work or args.run:
            parser.error("--paired 仅读取随书记录，不能与 --work、--run 同用")
        paired(json.loads(REF.read_text(encoding="utf-8"))["rows"])
    elif args.work is None:
        if args.run:
            parser.error("请同时指定 --work")
        summarize(json.loads(REF.read_text(encoding="utf-8")))
    else:
        if args.run and args.run.exists():
            parser.error("请更换记录文件名")
        if not (args.work/"rag-vectors.npy").exists():
            embed(args.work)
        result = search(args.work)
        show_retrieval(result["rows"])
        if args.run:
            ask(result)
            with args.run.open("x",encoding="utf-8") as f:
                json.dump(result,f,ensure_ascii=False,separators=(",",":"))
                f.write("\n")
            show_generation(result["rows"])
