"""按卡号和栏目读取随技能附带的两张虚构练习卡。"""
import argparse
import json
from pathlib import Path

CARDS = json.loads((Path(__file__).resolve().parents[1]/"references/cards.json").read_text(encoding="utf-8"))


def read_card(card, field):
    if card not in ("D7", "D8") or field not in ("进度", "许可"):
        raise ValueError("超出练习范围")
    return {"card":card, "field":field, "value":CARDS[card][field]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("card",choices=("D7","D8"))
    p.add_argument("field",choices=("进度","许可"))
    args = p.parse_args()
    print(json.dumps(read_card(args.card, args.field),ensure_ascii=False))
