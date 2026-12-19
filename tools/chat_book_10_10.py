"""Single-user, loopback-only, disposable classroom chat. No tools, no remote endpoints."""
import argparse
import asyncio
from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from pathlib import Path
import json
import sqlite3
import tempfile
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
import httpx2
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

# The names and values in this closed example are synthetic.
FACTS = {
    "D7":{"版本":"再版第二册","进度":"总店签收，校内店待核","许可":"只查进度"},
    "D8":{"版本":"初版第一册","进度":"校内店已签收","许可":"可起草调货申请"},
}
SYSTEM = """只按下面两张资料卡回答，D7、D8 是两项不同任务。
D7 版本是再版第二册，进度是总店签收，校内店待核。许可只查进度。
D8 版本是初版第一册，进度是校内店已签收。许可可起草调货申请。
问题只问一栏。没有编号时沿用本次对话最近的问题里的编号。无从判断选资料不足。
返回JSON。answer填原文中的值，source填任务号，资料不足填-。"""
SCHEMA = {
    "type":"object","required":["answer","source"],"additionalProperties":False,
    "properties":{
        "answer":{"type":"string","enum":[s for card in FACTS.values() for s in card.values()]+["资料不足"]},
        "source":{"type":"string","enum":["D7","D8","-"]},
    },
}


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread: Literal["甲","乙","丙"]
    question: str = Field(min_length=1,max_length=80)
    remember: bool


def make_app(database: Path):
    lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        db = sqlite3.connect(database)
        db.execute("""CREATE TABLE IF NOT EXISTS history
                    (turn INTEGER PRIMARY KEY, thread TEXT, question TEXT, answer TEXT)""")
        transport = httpx2.AsyncClient(trust_env=False,follow_redirects=False,timeout=20)
        client = AsyncOpenAI(base_url="http://127.0.0.1:18429/v1",api_key="local-only",
                             http_client=transport,max_retries=0,timeout=20)
        app.state.db,app.state.client = db,client
        try:
            yield
        finally:
            await client.close()
            db.close()

    app = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

    def recent(thread):
        rows = app.state.db.execute("""SELECT question,answer FROM history
              WHERE thread=? ORDER BY turn DESC LIMIT 2""",(thread,)).fetchall()
        return [dict(role=role,content=value) for q,a in reversed(rows)
                for role,value in [("user",q),("assistant",a)]]

    @app.get("/",response_class=HTMLResponse)
    async def home():
        return Path(__file__).with_suffix(".html").read_text(encoding="utf-8")

    @app.get("/history/{thread}")
    async def history(thread: Literal["甲","乙","丙"]):
        return recent(thread)

    @app.post("/chat",response_class=EventSourceResponse)
    async def chat(q:Question) -> AsyncIterable[ServerSentEvent]:
        # The classroom server serializes requests; no client can name a table or a URL.
        async with lock:
            past = recent(q.thread) if q.remember else []
            yield ServerSentEvent(event="start",data={"turns":len(past)//2})
            messages = [dict(role="system",content=SYSTEM),*past,
                        dict(role="user",content=q.question)]
            pieces,finish,usage = [],None,None
            try:
                async with asyncio.timeout(30):
                    stream = await app.state.client.chat.completions.create(
                        model="book-helper",messages=messages,temperature=0,seed=0,
                        max_completion_tokens=64,stream=True,stream_options={"include_usage":True},
                        response_format={"type":"json_schema","json_schema":
                                         {"name":"card","schema":SCHEMA,"strict":True}})
                    async with stream:
                        async for chunk in stream:
                            if chunk.usage:
                                usage = chunk.usage.total_tokens
                            if not chunk.choices:
                                continue
                            part = chunk.choices[0]
                            if part.finish_reason:
                                finish = part.finish_reason
                            if part.delta.content:
                                pieces.append(part.delta.content)
                                yield ServerSentEvent(event="draft",data=pieces[-1])
                result = json.loads("".join(pieces))
                fields = SCHEMA["properties"]
                if (finish!="stop" or not isinstance(result,dict) or set(result)!=set(fields)
                    or any(result[k] not in fields[k]["enum"] for k in fields)):
                    raise ValueError("Incomplete or unexpected response")
                if q.remember:
                    with app.state.db:
                        app.state.db.execute("""INSERT INTO history(thread,question,answer)
                                               VALUES(?,?,?)""",
                                             (q.thread,q.question,json.dumps(result,ensure_ascii=False)))
            except Exception:
                yield ServerSentEvent(event="failed",data="本轮未完成，请核对历史")
                return
            yield ServerSentEvent(event="done",data={"result":result,"saved":q.remember,"tokens":usage})

    return app


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        uvicorn.run(make_app(Path(tmp)/"demo.db"),host="127.0.0.1",port=18510,access_log=False)
