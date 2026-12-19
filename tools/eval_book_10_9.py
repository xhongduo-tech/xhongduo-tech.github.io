"""Five fixed feature tasks for inflection 0.5.1. Never run model text.
An isolated pytest invocation checks each reviewed candidate before any model calls.
"""
import argparse
from hashlib import sha256
from http.client import HTTPConnection
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments/10-9"
FILES = {
    "inflection/__init__.py":"3f2dfceedae1d0ff7399c238e70da02eb0c0a658e2f649ad1abe6cec36374c3f",
    "test_inflection.py":"f92c5085ba83c07192ca12fd024d828a734b7996226893bf9d72e649fc10200b",
}
# Signature extension, single line to replace, reviewed bodies, three new test inputs.
# The first new check is public. Only its failing/passing status can guide a retry.
TASKS = [
    ("dasherize","Allow any literal separator between words in place of each underscore.",
     "separator: str = '-'","return word.replace('_', '-')",
     ["return word.replace('_', '-')", "return word.replace('_', separator)",
      "return word.replace('_', separator, 1)"],
     [("book_id",":","book:id"),("my_book_id","::","my::book::id"),("A_B","","AB")]),
    ("humanize","keep_id=True keeps the final id as a word. Preserve standard case and spacing.",
     "keep_id: bool = False",'word = re.sub(r"_id$", "", word)',
     ['word = word if keep_id else re.sub(r"_id$", "", word)',
      'word = re.sub(r"_id$", "", word)', 'word = word'],
     [("book_id",True,"Book id"),("shelf_book_id",True,"Shelf book id"),("item_id",False,"Item")]),
    ("ordinalize","uppercase=True uppercases the suffix. Keep signs and English ordinal rules.",
     "uppercase: bool = False",'return "{}{}".format(number, ordinal(number))',
     ['return f"{number}{ordinal(number).upper()}"',
      'return f"{number}ST" if uppercase else f"{number}{ordinal(number)}"',
      'return f"{number}{ordinal(number).upper() if uppercase else ordinal(number)}"'],
     [(1,True,"1ST"),(-22,True,"-22ND"),(113,True,"113TH")]),
    ("parameterize","keep_case=True preserves mixed case after the existing cleanup.",
     "keep_case: bool = False","return string.lower()",
     ["return string if keep_case else string.lower()",
      "return string.upper() if keep_case else string.lower()", "return string"],
     [("ISBN 42",True,"ISBN-42"),("Café Guide!",True,"Cafe-Guide"),("ABC",False,"abc")]),
    ("tableize","plural=False keeps the underscored input singular. Keep old behavior by default.",
     "plural: bool = True","return pluralize(underscore(word))",
     ["return pluralize(underscore(word)) if plural else word",
      "return pluralize(underscore(word)) if plural else underscore(word)",
      "return underscore(word)"],
     [("book",False,"book"),("BookShelf",False,"book_shelf"),("BookCategory",True,"book_categories")]),
]


def material(task,body,source):
    name,_,param,line,_,_ = task
    start = source.index("def "+name+"(")
    stop = source.index("\n\ndef ",start+4)
    old = source[start:stop]
    assert old.count(line)==1
    assert old.count(") -> str:")==1
    updated = old.replace(") -> str:",", *, "+param+") -> str:").replace(line,body)
    return source[:start]+updated+source[stop:]


def tests(folder,path):
    result = subprocess.run([sys.executable,"-I","-B","-m","pytest","--disable-plugin-autoload",
                             "-p","no:cacheprovider","-q","--tb=no",path],
                            cwd=folder,capture_output=True,text=True,timeout=30,env={})
    if result.returncode not in (0,1):
        raise RuntimeError(result.stdout+result.stderr)
    m = re.search(r"(\d+) passed",result.stdout)
    return int(m[1]) if m else 0


def suite(base):
    code, checks = [ (base/name).read_bytes() for name in FILES ]
    assert [sha256(s).hexdigest() for s in [code,checks]] == list(FILES.values())
    source = code.decode()
    def check(contents,task=None):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"inflection").mkdir()
            (folder/"inflection/__init__.py").write_text(contents,encoding="utf-8")
            (folder/"test_inflection.py").write_bytes(checks)
            out = {"original":tests(folder,"test_inflection.py")}
            if task:
                name,_,param,_,_,cases = task
                for i,(arg,value,expected) in enumerate(cases):
                    text = ("import inflection\n\ndef test_new():\n"
                            f"    assert inflection.{name}({arg!r}, {param.split(':')[0]}={value!r}) == {expected!r}\n")
                    test = f"test_{i}.py"
                    (folder/test).write_text(text,encoding="utf-8")
                    out[("public","extra1","extra2")[i]] = tests(folder,test)
            return out
    assert check(source)=={"original":455}
    result = {}
    for task in TASKS:
        options = {}
        for key,body in zip("ABC",task[4]):
            options[key] = check(material(task,body,source),task)
        print(task[0],options,flush=True)
        assert sum(map(passed,options.values())) == 1
        result[task[0]] = options
    return dict(hashes=FILES,pytest=version("pytest"),checks=result)


def passed(result):
    return result == {"original":455,"public":1,"extra1":1,"extra2":1}


def request(task,options,feedback=""):
    name,issue,param,old,lines,cases = task
    first,kw,out = cases[0]
    sample = f"{name}({first!r}, {param.split(':')[0]}={kw!r}) == {out!r}"
    choices = "\n".join(k+" "+lines["ABC".index(k)] for k in options)
    prompt = (f"Choose a Python patch. {issue} Old calls must still work.\n"
              f"Function {name}, added keyword-only argument {param}.\n"
              f"Replace this line: {old}\nExample: {sample}\n{feedback}\n"
              f"{choices}\nReturn JSON with choice.")
    schema = dict(type="object",required=["choice"],additionalProperties=False,
                  properties={"choice":{"type":"string","enum":list(options)}})
    body = dict(model="book-helper",temperature=0,seed=0,max_completion_tokens=40,
                messages=[dict(role="user",content=prompt)],
                response_format=dict(type="json_schema",
                                     json_schema=dict(name="pick",strict=True,schema=schema)))
    conn = HTTPConnection("127.0.0.1",18429,timeout=30)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
        resp = conn.getresponse()
        assert resp.status==200,resp.status
        data = json.load(resp)
    finally:
        conn.close()
    choice = data["choices"][0]
    assert choice["finish_reason"]=="stop"
    value = json.loads(choice["message"]["content"])["choice"]
    assert value in options
    return dict(choice=value,tokens=data["usage"]["total_tokens"])


def assess(ref,rotate=False):
    records = {}
    for task in TASKS:
        name = task[0]
        mapping = dict(zip("ABC","BCA" if rotate else "ABC"))
        shifted = (*task[:4],[task[4]["ABC".index(mapping[k])] for k in "ABC"],task[5])
        result = [request(shifted,"ABC")]
        key = result[0]["choice"]
        score = ref["checks"][name][mapping[key]]
        if score["original"]!=455 or score["public"]!=1:
            feedback = (f"{key} failed. Original tests passed {score['original']}/455, "
                        f"example passed {score['public']}/1. Choose another patch.")
            result.append(request(shifted,"ABC".replace(key,""),feedback))
        if rotate:
            for row in result:
                row["shown"] = row["choice"]
                row["choice"] = mapping[row["shown"]]
        records[name] = result
    return records


def report(ref,answers):
    for label,records in answers.items():
        print(label)
        for repeat in [False,True]:
            success = tokens = calls = 0
            for task in TASKS:
                name = task[0]
                rows = records[name]
                scores = ref["checks"][name]
                for row in rows:
                    if "shown" in row:
                        assert row["choice"] == "BCA"["ABC".index(row["shown"])]
                first = scores[rows[0]["choice"]]
                assert len(rows)==1+int(first["original"]!=455 or first["public"]!=1)
                if len(rows)==2:
                    assert rows[0]["choice"]!=rows[1]["choice"]
                used = rows if repeat else rows[:1]
                picked = used[-1]["choice"]
                ok = passed(scores[picked])
                success += ok
                calls += len(used)
                tokens += sum(r["tokens"] for r in used)
                print(name,picked,scores[picked],ok)
            print("retry",repeat,"solved",success,"calls",calls,"tokens",tokens)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--project",type=Path,help="verified local inflection 0.5.1 directory")
    group.add_argument("--model",choices=["general","coder"])
    parser.add_argument("--out",type=Path)
    parser.add_argument("--rotate",action="store_true",help="present candidates in B,C,A order")
    args = parser.parse_args()
    if args.project or args.model:
        if not args.out or args.out.exists():
            parser.error("choose a new --out path")
        if args.project:
            data = suite(args.project)
        else:
            ref = json.loads((ROOT/"suite.json").read_text())
            data = assess(ref,args.rotate)
            report(ref,{args.model:data})
        with args.out.open("x",encoding="utf-8") as out:
            json.dump(data,out,indent=2)
            out.write("\n")
    else:
        report(json.loads((ROOT/"suite.json").read_text()),
               {k:json.loads((ROOT/f"{k}.json").read_text()) for k in ("general","coder","general-rotate","coder-rotate")})
