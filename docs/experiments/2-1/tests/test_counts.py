import json
from pathlib import Path

import pytest

from book_count import top_words
from book_count.cli import main


@pytest.fixture
def orders(tmp_path: Path) -> Path:
    path = tmp_path / "orders.txt"
    path.write_text("再版 初版 再版\nPython 初版 PYTHON\n再版\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "k", "expected"),
    [
        ("  \n", 3, []),
        ("再版 初版 再版", 1, [("再版", 2)]),
        ("B a A b", 8, [("b", 2), ("a", 2)]),
        ("书店书店", 2, [("书店书店", 1)]),
        ("书 书，", 2, [("书", 1), ("书，", 1)]),
    ],
)
def test_top_words(text: str, k: int, expected: list[tuple[str, int]]) -> None:
    assert top_words(iter(text.splitlines()), k=k) == expected


def test_reject_zero() -> None:
    with pytest.raises(ValueError, match="正整数"):
        top_words(["再版"], k=0)


def test_reject_boolean_limit() -> None:
    with pytest.raises(ValueError, match="正整数"):
        top_words(["再版"], k=True)


def test_reject_bare_string() -> None:
    with pytest.raises(TypeError, match="一组文本行"):
        top_words("再版 初版")


def test_default_limit_and_consumption() -> None:
    lines = iter(["甲 乙 丙", "丁 丁"])
    assert top_words(lines) == [("丁", 2), ("甲", 1), ("乙", 1)]
    assert top_words(lines) == []


def test_cli(orders: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(orders), "-k", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == [["再版", 3], ["初版", 2]]


@pytest.mark.parametrize("failure", ["missing", "bad_encoding", "bad_k"])
def test_errors(failure: str, orders: Path, capsys: pytest.CaptureFixture[str]) -> None:
    if failure == "missing":
        orders.unlink()
    if failure == "bad_encoding":
        orders.write_bytes(b"\xff")
    with pytest.raises(SystemExit) as exc:
        main([str(orders), "-k", "0" if failure == "bad_k" else "2"])
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.err and not captured.out


def test_merge_order() -> None:
    from collections import Counter

    a = Counter(["再版", "初版", "再版"])
    b = Counter("Python 初版 PYTHON 再版".casefold().split())
    assert a + b == b + a
    assert (a + b).most_common(2)[1] == ("初版", 2)
    assert (b + a).most_common(2)[1] == ("python", 2)


def test_env_and_log(
    orders: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOOK_K", "1")
    assert main([str(orders), "--log"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == [["再版", 3]]
    assert json.loads(captured.err) == {"event": "counted", "rows": 1}
    assert main([str(orders), "-k", "2"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2


def test_empty_file(orders: Path, capsys: pytest.CaptureFixture[str]) -> None:
    orders.write_text("", encoding="utf-8")
    assert main([str(orders), "-k", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_invalid_default(
    orders: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOOK_K", "two")
    with pytest.raises(SystemExit) as exc:
        main([str(orders)])
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.err and not captured.out


def test_explicit_overrides_invalid_default(
    orders: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOOK_K", "two")
    assert main([str(orders), "-k", "2"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out) == [["再版", 3], ["初版", 2]]
