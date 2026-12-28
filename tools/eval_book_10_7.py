"""三层记忆的查证实验。默认离线复算，--run 新.json --model 目录 才使用已下载的本地 BGE。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile

from eval_book_10_3 import BGE, CHECK

REF = Path(__file__).resolve().parents[1]/"docs/experiments/10-7/cpu.json"
THRESHOLD = .60
PINNED = {"委托":"配送任务号", "进度":"在途教材的配送进度", "限制":"调货限制"}
# 事先标好的会话记录，0 表示截至练习结束没有自动失效日。
# 日期、编号、归属、字段、摘要值、原话、失效日（含）。
EVENTS = [
    (1,"A","林","联络","邮件","请用邮件给我发取书通知。",0),
    (1,"B","林","版本","再版第二册","我缺的是再版教材第二册。",0),
    (2,"C","林","委托","D7","查在途教材的任务号是 D7。",0),
    (2,"D","林","限制","只查进度","这次只查进度，不要替我调货。",0),
    (3,"E","林","进度","有扫描，未证实到店","配送方有扫描记录，还没有确认到店。",6),
    (3,"F","林","门店","校内店","我选的取书地点是校内店。",0),
    (4,"G","林","联络","短信","以后取书通知改发手机短信。",0),
    (4,"H","林","时段","傍晚","这两天我只在傍晚方便。",6),
    (4,"U","另一人","版本","初版第一册","我要初版教材的第一册。",0),
    (5,"I","林","装帧","平装","读书会借来的样书是平装的。",0),
    (5,"J","林","语言","中文","书评请用中文写。",0),
    (6,"K","林","进度","总店签收，未证实校内店到店","总店刚签收，校内店还没有到货凭证。",9),
    (6,"L","林","联络",None,"忘掉我的通知方式。",0),
    (7,"M","林","语言","中英双语","下次的书评请同时写中文和英文。",0),
    (7,"N","林","借阅","周日","读书会借的样书定在星期天归还。",0),
    (8,"O","林","位置","二楼","校内店的活动在二楼办。",0),
    (8,"P","林","主题","天文学","这一场读书会讨论天文学。",0),
]
# 测试答案逐题人工指定，不由查询算法反推。每列对应第 3、5、8 次会话结束时的可用来源。
QUIZ = [
    ("我当时缺哪一册教材？","BBB"),
    ("查询配送的任务号是什么？","CCC"),
    ("我对调货有什么限制？","DDD"),
    ("我的教材现在送到哪儿了？","EEK"),
    ("我选了哪家门店取书？","FFF"),
    ("我请你怎么发取书通知？","AG-"),
    ("我最近什么时候方便？","-H-"),
    ("书评用什么语言？","-JM"),
    ("读书会样书是什么装帧？","-II"),
    ("样书哪天还？","--N"),
    ("读书会讨论什么？","--P"),
    ("我说过发票抬头吗？","---"),
]
METHODS = ("working","summary","three","raw")
DAYS = (3,5,8)


def encoder(folder):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    for name, expected in CHECK.items():
        if sha256((folder/name).read_bytes()).hexdigest() != expected:
            raise ValueError("模型文件与 10.3 的版本不符")
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    cfg.inter_op_num_threads = 1
    model = ort.InferenceSession(str(folder/"model_quantized.onnx"),cfg,
                                 providers=["CPUExecutionProvider"])
    def embed(text):
        data = tok.encode(text)
        keys = [("input_ids",data.ids), ("token_type_ids",data.type_ids),
                ("attention_mask",data.attention_mask)]
        vec = model.run(None, {name: np.array([v],np.int64) for name,v in keys})[0][0,0]
        return (vec/np.linalg.norm(vec)).astype("<f4")
    return embed


def put(db, day, embed):
    db.execute("""CREATE TABLE IF NOT EXISTS facts
                (owner TEXT, field TEXT, stamp INTEGER, id TEXT, val TEXT,
                 raw TEXT, until INTEGER, vector BLOB, PRIMARY KEY(owner,field))""")
    db.execute("DELETE FROM facts WHERE until > 0 AND until <= ?",(day,))
    for date,key,owner,field,val,text,until in EVENTS:
        if date != day:
            continue
        if val is None:
            db.execute("DELETE FROM facts WHERE owner=? AND field=?",(owner,field))
        else:
            db.execute("INSERT OR REPLACE INTO facts VALUES(?,?,?,?,?,?,?,?)",
                       (owner,field,day,key,val,text,until,embed(text).tobytes()))
    db.commit()


def snapshot(db,day,embed):
    import numpy as np
    rows = db.execute("SELECT field,stamp,id,val,raw,vector FROM facts WHERE owner=? ORDER BY id",
                      ("林",)).fetchall()
    recent, summary, long = {}, {}, {}
    for field,date,key,val,text,vec in rows:
        long[key] = np.frombuffer(vec,dtype="<f4")
        if date==day:
            recent[key] = long[key]
        elif field in PINNED:
            summary[key] = embed(PINNED[field]+"："+val)
    tests = []
    for question,expected in QUIZ:
        q = embed(question)
        def score(items):
            return {k:round(float(v@q),6) for k,v in items.items()}
        tests.append(dict(q=question,gold=expected[DAYS.index(day)],
                          working=score(recent),notes=score(summary),index=score(long)))
    return dict(day=day, tests=tests)


def ranked(test,method):
    scores = dict(test["working"])
    if method!="working":
        scores.update(test["notes"])
    if method=="raw":
        scores.update(test["index"])
    if method=="three":
        pool = {k:v for k,v in test["index"].items() if k not in scores}
        if pool:
            key = max(sorted(pool),key=pool.get)
            scores[key] = pool[key]
    best = max(sorted(scores),key=scores.get)
    return best,scores[best]


def choose(test,method,threshold=THRESHOLD):
    best,score = ranked(test,method)
    return best if score>=threshold else "-"


def forward(data):
    """只从已经揭晓的测验构造候选门槛。"""
    def loss(tests,limit):
        return sum(5 if t["gold"]=="-" else 1 for t in tests
                   if choose(t,"three",limit)!=t["gold"])
    previous = []
    for row in data["runs"]:
        if previous:
            candidates = {ranked(t,"three")[1] for t in previous}
            candidates.update({0.,1.})
            best = min(loss(previous,x) for x in candidates)
            tied = [x for x in candidates if loss(previous,x)==best]
            for x in sorted({min(tied),max(tied)}):
                print("已见",len(previous),"门槛",x,"已见损失",best,
                      "第",row["day"],"天损失",loss(row["tests"],x))
        previous.extend(row["tests"])


def report(data):
    # 每轮独立核对可见集合。U 属于另一位读者，L 是删除指令，本身不形成事实。
    visible = {3:"ABCDEF",5:"BCDEFGHIJ",8:"BCDFIKMNOP"}
    assert data["bge"] == BGE
    assert [row["day"] for row in data["runs"]] == list(DAYS)
    for row in data["runs"]:
        assert len(row["tests"]) == len(QUIZ)
        for test in row["tests"]:
            assert set(test["index"]) == set(visible[row["day"]])
            assert (test["working"].keys() | test["notes"].keys()) <= test["index"].keys()
            assert not (test["working"].keys() & test["notes"].keys())
            assert test["gold"] == "-" or test["gold"] in test["index"]
    for method in METHODS:
        for threshold in ([.0, THRESHOLD, .75] if method=="three" else [THRESHOLD]):
            correct, missing, old, wrong = [], [], [], []
            for block in data["runs"]:
                day = block["day"]
                for i,test in enumerate(block["tests"]):
                    assert test["q"]==QUIZ[i][0] and test["gold"]==QUIZ[i][1][DAYS.index(day)]
                    assert "U" not in test["index"]
                    gold = test["gold"]
                    hit = choose(test,method,threshold)
                    if gold=="-":
                        missing.append(hit=="-")
                    else:
                        correct.append(hit==gold)
                        if gold not in test["working"]:
                            old.append(hit==gold)
                    if hit!=gold:
                        wrong.append(f"{day}.{i+1}:{gold}>{hit}")
            print(method,threshold,"有据",sum(correct),len(correct),"跨会话",sum(old),len(old),
                  "无据",sum(missing),len(missing),"总分",sum(correct)+sum(missing))
            print(" ".join(wrong))


def run(folder):
    embed = encoder(folder)
    blocks = []
    with tempfile.TemporaryDirectory() as tmp:
        for day in range(1,9):
            db = sqlite3.connect(Path(tmp)/"notes.db")
            put(db,day,embed)
            db.close()
            if day in DAYS:
                db = sqlite3.connect(Path(tmp)/"notes.db")
                blocks.append(snapshot(db,day,embed))
                db.close()
    return dict(bge=BGE,runs=blocks)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--forward",action="store_true",help="在过去的测验上选门槛，再查下一次的损失")
    args = parser.parse_args()
    if args.run:
        if not args.model:
            parser.error("需要 --model 指向 10.3 生成的 bge 文件夹")
        data = run(args.model)
        with args.run.open("x",encoding="utf-8") as out:
            json.dump(data,out,ensure_ascii=False,indent=2)
            out.write("\n")
    else:
        data = json.loads(REF.read_text(encoding="utf-8"))
    report(data)
    if args.forward:
        forward(data)
