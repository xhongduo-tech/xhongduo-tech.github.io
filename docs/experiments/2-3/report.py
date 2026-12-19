"""2.3 A finite report. No network destinations or user-supplied paths."""
import asyncio

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent

app = FastAPI()
LINES = ("已收集 20 条咨询", "预留单 12 张", "其中 4 张缺少确认")


async def rows():
    for line in LINES:
        await asyncio.sleep(0.04)
        yield line


@app.get("/report")
async def report():
    return [line async for line in rows()]


@app.get("/report/events", response_class=EventSourceResponse)
async def events():
    seq = 0
    async for line in rows():
        seq += 1
        yield ServerSentEvent(id=str(seq), event="row", data=line)
    yield ServerSentEvent(event="done", data=seq)
