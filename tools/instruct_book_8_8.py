"""用本机 llama.cpp b13368 的 llama-completion 让 Qwen2.5-0.5B-Instruct 提议指令。
任务范围固定，老师给出不同问法，算分与验收必须另行完成。
python3.12 tools/instruct_book_8_8.py /path/to/llama-completion /path/to/weights.gguf raw.json
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


MODEL="74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
SEEDS=[("求两类总个数","图和题一共有多少个？","图数与题数相加。"),
       ("只读出插图的数量","有几张图？","报出图的数量。"),
       ("只读出练习题的数量","有几道题？","报出题的数量。"),
       ("比较两类的数量","图和题哪种更多？","图多还是题多？")]
ROLES=["刚到店的顾客","学校老师","图书管理员","正在做习题的小学生","书店店员","中文编辑"]


def propose(engine,gguf):
    assert hashlib.sha256(gguf.read_bytes()).hexdigest()==MODEL
    rows=[]
    for j,role in enumerate(ROLES*2):
        for i,(goal,a,b) in enumerate(SEEDS):
            prompt=(f"背景：书卡已经列出插图数和练习题数。你是{role}。"
                    f"任务是{goal}。参考两条问法“{a}”“{b}”，"
                    "再写8条不同的简短中文问法，保持意思不变。"
                    "只能问问题，不要给出答案，不要用具体数字。每行一个问题。")
            if j>=len(ROLES):
                prompt=(f"用{role}的口吻，改写“{a}”。"
                        "只使用“插图”和“练习题”两个名词中的相关词。"
                        f"每句都要求别人{goal}，不要改成判断题。"
                        "请列举不同问法，每行一个问句，至少6条，不要重复。")
            chat=("<|im_start|>system\n你是写作助手。<|im_end|>\n"
                  "<|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n")
            seed=88+4*j+i
            args=[str(engine),"--offline","--device","none","-ngl","0","--no-op-offload",
                  "-t","2","-tb","2","-c","1024","--no-conversation","--no-display-prompt",
                  "--temp","0.85","--top-k","40","--top-p","0.95","--seed",str(seed),
                  "-m",str(gguf),"-n","192","-p",chat]
            value=subprocess.run(args,capture_output=True,text=True,errors="replace",check=True,timeout=120).stdout.strip()
            rows.append(dict(seed=seed,task=i,role=role,text=value))
            print(seed,i,value[:60],flush=True)
    return dict(gguf=MODEL,engine="b13368",rows=rows)


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("python3.12 tools/instruct_book_8_8.py /path/to/llama-completion weights.gguf raw.json")
    binary,model,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(propose(binary,model),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
