"""Python 3.12 + 官方 mcp 2.4.0。默认在本机通过 stdio 测试三个工具与一份资源。"""
import asyncio
from pathlib import Path
import sys
from typing import Annotated, Literal
from pydantic import Field

from mcp import Client, StdioServerParameters
from mcp.server import MCPServer

Hour = Annotated[int, Field(ge=0, le=72, strict=True)]
URI = "book://lesson/time"
service = MCPServer("book", log_level="WARNING")


@service.resource(URI)
def convention() -> str:
    """本次示例的单位与判断边界。"""
    return "周四18时记为0小时。差值等于0时只报临界。"


@service.tool()
def receipt(order: Literal["R7", "R8"]) -> str:
    """只读。查询给定练习订单的已确认期限，以小时计。"""
    return {"R7": "0", "R8": "24"}[order]


@service.tool()
def rule(store: Literal["校内店", "总店"]) -> str:
    """只读。查询门店教材的一般保留时长，以小时计。"""
    return {"校内店": "24", "总店": "48"}[store]


@service.tool()
def remaining(cutoff: Hour, arrival: Hour) -> str:
    """只算本周练习时刻之差，返回剩余小时数。"""
    return str(cutoff-arrival)


async def check():
    sub = StdioServerParameters(command=sys.executable,
                                args=[str(Path(__file__).resolve()),"--serve"])
    async with Client(sub,read_timeout_seconds=15) as client:
        print("协议",client.protocol_version)
        tools = sorted(t.name for t in (await client.list_tools()).tools)
        resources = [str(r.uri) for r in (await client.list_resources()).resources]
        assert tools == ["receipt","remaining","rule"] and resources == [URI]
        print("工具",*tools)
        text = (await client.read_resource(URI)).contents[0].text
        assert text == convention()
        print("资源",resources[0],text)

        async def query(name, **args):
            reply = await client.call_tool(name,args)
            assert not reply.is_error
            return int(reply.content[0].text)

        cutoff = await query("receipt",order="R7")
        hours = await query("rule",store="校内店")
        actual = await query("remaining",cutoff=cutoff,arrival=23)
        usual = await query("remaining",cutoff=hours,arrival=23)
        assert (actual,usual) == (-23,1)
        print("回执",actual,"一般规则",usual)
        fail = await client.call_tool("remaining",{"cutoff":0,"arrival":73})
        assert fail.is_error
        print("拒收越界时间",fail.is_error)


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        service.run(transport="stdio")
    elif not sys.argv[1:]:
        asyncio.run(check())
    else:
        raise SystemExit("仅支持无参数或 --serve")
