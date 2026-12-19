"""Read-only MCP endpoint for the two public practice cards. Python 3.12, mcp 2.4.0."""
from pathlib import Path
import sys
from typing import Literal
from mcp.server import MCPServer
from pydantic import BaseModel

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"docs/experiments/10-12/check-delivery/scripts"))
from check import read_card


class Entry(BaseModel):
    card: Literal["D7","D8"]
    field: Literal["进度","许可"]
    value: str


service = MCPServer("book-practice",log_level="WARNING")


@service.tool()
def delivery(card: Literal["D7","D8"], field: Literal["进度","许可"]) -> Entry:
    """查书店练习卡 D7 或 D8 的配送进度或记录许可。限单卡只读查询。查版本、写申请和改订单不适用。"""
    return Entry(**read_card(card,field))


if __name__ == "__main__":
    service.run(transport="stdio")
