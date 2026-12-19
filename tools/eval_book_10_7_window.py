"""同一张配送卡放在不同位置。默认重放，--run 新.json 才连接本机 llama.cpp。"""
from collections import defaultdict
import argparse
import json
from pathlib import Path

from eval_book_10_8 import read,select

REF = Path(__file__).resolve().parents[1]/"docs/experiments/10-7/window.json"


def questions():
    for k in range(7,13):
        for n in (1,5,15):
            cards = [("1",f"D{k} 现行 总店签收，校内店待核")]
            cards += [(str(i+1),f"D{k+10+i} 现行 校内店已签收") for i in range(1,n)]
            # 让目标卡的编号随题目轮换；变换它的文本位置时该编号保持不变。
            cards = [(str(1+((i+k-7)%n)),val) for i,(_,val) in enumerate(cards)]
            target = cards[0]
            for pos in sorted({0,n//2,n-1}):
                order = cards[1:]
                order.insert(pos,target)
                yield f"D{k}",n,pos+1,target[0],{"scan":dict(order)}


def measure():
    return [select("研究员",code,cards) for code,_,_,_,cards in questions()]


def report(data):
    records = defaultdict(list)
    for (_,n,pos,gold,cards),trial in zip(questions(),data,strict=True):
        assert trial["report"] == read(cards,trial["actions"])
        records[n,pos].append((gold,trial["actions"]["scan"],trial["prompt"]))
    for name,group in records.items():
        hits = sum(a==b for a,b,_ in group)
        print(name,hits,"/",len(group),[c for _,_,c in group],
              "应选",[a for a,_,_ in group],"实际",[b for _,b,_ in group])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.run:
        data = measure()
        with args.run.open("x",encoding="utf-8") as out:
            json.dump(data,out,ensure_ascii=False,indent=2)
            out.write("\n")
    else:
        data = json.loads(REF.read_text(encoding="utf-8"))
    report(data)
