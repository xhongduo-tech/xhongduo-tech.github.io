"""10.4 的 CPU 检索实验。默认只读课堂记录，--run 指定空目录后实测。
所有算法接收同一批归一化的 32 维合成向量。每次搜索只发一个查询。
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

N, DIM, GROUPS, Q, K, REPEATS = 1_000_000, 32, 4096, 512, 10, 3
PLANS = {"Flat":[0], "IVF":[1,4,16,64],
         "IVF-PQ":[1,4,16,64], "HNSW":[16,32,64,128]}
REF = Path(__file__).resolve().parents[1] / "docs/experiments/10-4/cpu.json"


def peak():
    divisor = 2**20 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/divisor,2)


def make_data(n):
    import numpy as np
    rng = np.random.default_rng(3104)
    centers = rng.standard_normal((GROUPS,DIM),dtype=np.float32)
    def sample(size):
        x = centers[rng.integers(GROUPS,size=size)]
        x += .65 * rng.standard_normal((size,DIM),dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x
    queries = sample(Q)
    vectors = np.empty((n,DIM),dtype=np.float32)
    for lo in range(0,n,10000):
        vectors[lo:lo+10000] = sample(min(10000,n-lo))
    return vectors, queries


def build(algo,n,tmp):
    import faiss
    import numpy as np
    faiss.omp_set_num_threads(1)
    vectors, queries = make_data(n)
    np.save(tmp/"queries.npy", queries)
    t0 = perf_counter()
    if algo == "Flat":
        index = faiss.IndexFlatL2(DIM)
    elif algo in ("IVF","IVF-PQ"):
        coarse = faiss.IndexFlatL2(DIM)
        if algo=="IVF":
            index = faiss.IndexIVFFlat(coarse,DIM,1024)
        else:
            index = faiss.IndexIVFPQ(coarse,DIM,1024,8,8)
            index.use_precomputed_table = -1
            index.pq.cp.niter = 12
        index.cp.niter = 12
        index.train(vectors[:min(n,65536)])
    else:
        index = faiss.IndexHNSWFlat(DIM,16)
        index.hnsw.efConstruction = 80
    t1 = perf_counter()
    for start in range(0,n,10000):
        index.add(vectors[start:start+10000])
        if index.ntotal % 100000 == 0:
            print(algo,index.ntotal,round(perf_counter()-t0,2),flush=True)
    t2 = perf_counter()
    assert index.ntotal == n
    file = tmp/"vectors.idx"
    faiss.write_index(index,str(file))
    entry = dict(init_train_s=round(t1-t0,3),add_s=round(t2-t1,3),
                 build_peak_mib=peak(),file_bytes=file.stat().st_size)
    (tmp/"entry.json").write_text(json.dumps(entry))


def benchmark(algo,tmp):
    import faiss
    import numpy as np
    faiss.omp_set_num_threads(1)
    queries = np.load(tmp/"queries.npy")
    result = json.loads((tmp/"entry.json").read_text())
    result.update(preload_peak_mib=peak(),settings=[])
    index = faiss.read_index(str(tmp/"vectors.idx"))
    for knob in PLANS[algo]:
        if algo.startswith("IVF"):
            index.nprobe = knob
        if algo == "HNSW":
            index.hnsw.efSearch = knob
        for i in range(8):
            index.search(queries[i:i+1],K)
        ids = [None]*Q
        latency = []
        gen = np.random.default_rng(314)
        order = [int(i) for _ in range(REPEATS) for i in gen.permutation(Q)]
        start = perf_counter()
        for i in order:
            q = queries[i:i+1]
            t = perf_counter()
            _, rows = index.search(q,K)
            latency.append((perf_counter()-t)*1000)
            ids[i] = rows[0].tolist()
        elapsed = perf_counter()-start
        if algo=="Flat":
            np.save(tmp/"reference.npy",ids)
        truth = np.load(tmp/"reference.npy")
        hits = sum(len(set(row).intersection(gold)) for row,gold in zip(ids,truth))
        entry = dict(knob=knob,hits=hits,recall=round(hits/(K*Q),6),
                     p50_ms=round(statistics.median(latency),5),
                     p95_ms=round(sorted(latency)[math.ceil(.95*len(order))-1],5),
                     qps=round(len(order)/elapsed,1),elapsed_s=round(elapsed,7))
        result["settings"].append(entry)
        print(algo,entry,flush=True)
    result["search_peak_mib"] = peak()
    (tmp/"entry.json").write_text(json.dumps(result))


def report(body):
    print(body["environment"])
    for name, row in body["results"].items():
        print(name, "索引 MiB", round(row["file_bytes"]/2**20,2),
              "查询进程峰值 MiB", row["search_peak_mib"])
        for item in row["settings"]:
            print(item["knob"], item["hits"], item["recall"], item["p95_ms"], item["qps"])


def check_embeddings(work, *, cosine_only=False):
    """读回 10.3 的向量，只让第四版入选。回传前 10 名的重合数，另查首位与前三位是否含已标注的条文。"""
    import numpy as np
    from eval_book_10_3 import corpus, REF as original
    base = json.loads(original.read_text(encoding="utf-8"))
    stamp = json.loads((work/"rag-vectors.json").read_text())
    assert stamp["text_digest"]==base["embedding"]["text_digest"]
    x = np.load(work/"rag-vectors.npy")
    active = np.array([i for i,p in enumerate(corpus()) if p.revision==4])
    gold = np.array([r["gold"] for r in base["rows"] if r["gold"] is not None])
    # 只取前 40 道有标准段号的题。
    v = np.vstack((x[active],x[20000:20000+len(gold)]))
    exact = None
    modes = ("512","256","128","64","int8","sign")
    if cosine_only:
        modes += ("int8-no-scale",)
    for mode in modes:
        if mode.startswith("int8"):
            step = np.max(np.abs(v),axis=1,keepdims=True)/127
            if not np.all(step>0):
                raise ValueError("本次余弦比较不接受零向量")
            codes = np.rint(v/step).astype(np.int8)
            y = codes.astype(np.float32)
            if mode=="int8":
                y *= step
        elif mode=="sign":
            y = np.where(v>=0,1.,-1.).astype(np.float32)
        else:
            y = v[:,:int(mode)]
        normalized = y/np.linalg.norm(y,axis=1,keepdims=True)
        scores = normalized[len(active):]@normalized[:len(active)].T
        rows = active[np.argsort(-scores,axis=1,kind="stable")[:,:10]]
        if exact is None:
            exact = rows.copy()
        if mode=="int8":
            scaled_scores,scaled_rows = scores,rows
        common = sum(len(set(a).intersection(b)) for a,b in zip(rows,exact))
        print(mode,common,int((rows[:,0]==gold).sum()),int((rows[:,:3]==gold[:,None]).sum()))
        if mode=="int8-no-scale":
            print("每排字节",codes[0].nbytes,"前十顺序有变的题数",
                  int((scaled_rows!=rows).any(axis=1).sum()),"分数最大绝对差",
                  float(np.max(np.abs(scaled_scores-scores))))


def run(n, target):
    import faiss
    import numpy as np
    target.mkdir(exist_ok=False)
    env = dict(python=platform.python_version(),numpy=np.__version__,faiss=faiss.__version__,
               os=platform.platform(),cpu=platform.machine(),threads=1,n=n,d=DIM,q=Q,k=K,repeats=REPEATS)
    body = dict(environment=env,results={})
    with tempfile.TemporaryDirectory(dir=target) as work:
        for algorithm in PLANS:
            for mode in ("build","query"):
                subprocess.run([sys.executable,__file__,"--worker",mode,algorithm,work,
                                "--n",str(n)],check=True)
            body["results"][algorithm] = json.loads((Path(work)/"entry.json").read_text())
            (target/"cpu.json").write_text(json.dumps(body,indent=2)+"\n")
    report(body)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--embeddings",type=Path,help="另测第 10.3 章生成的向量目录")
    parser.add_argument("--cosine-only",action="store_true",help="另测每排八位整数不存尺度的余弦排序")
    parser.add_argument("--n",type=int,default=N)
    parser.add_argument("--worker",nargs=3,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cosine_only and not args.embeddings:
        parser.error("--cosine-only 需要 --embeddings 指向 10.3 的向量目录")
    if args.worker:
        mode,algo,path = args.worker
        if mode=="build":
            build(algo,args.n,Path(path))
        else:
            benchmark(algo,Path(path))
    elif args.embeddings:
        check_embeddings(args.embeddings,cosine_only=args.cosine_only)
    elif args.run:
        if not 40000 <= args.n <= N:
            parser.error("请选 40000 至 1000000 条向量")
        run(args.n,args.run)
    else:
        report(json.loads(REF.read_text()))
