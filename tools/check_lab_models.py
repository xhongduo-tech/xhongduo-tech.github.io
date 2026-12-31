"""遍历参数实验的全部组合，把手机页面的读数与可信的本地下载脚本、独立算式核对。

先构建 dist/ 并提供本地 HTTP 预览。只执行本机 dist/ 内的项目代码。
"""
from __future__ import annotations

import argparse
import io
import re
import runpy
from contextlib import redirect_stdout
from math import comb
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

PROJECTS = Path(__file__).resolve().parents[1] / "dist/book"


def reference(slug, data, args):
    if slug == "link-overlap":
        return data["transfer"](*args)
    if slug == "snapshot-queue":
        rows = list(data["log_saves"](*args))
        return sum(r[1]-r[0] for r in rows), rows[-1][1], rows[-1][3]
    if slug == "arena-gaps":
        first, best = data["inspect"](*args)
        return first[1], best[1], best[2]
    if slug == "attention-shards":
        return data["compare"](*args)
    if slug == "prefill-turn":
        return data["report"](*args)
    if slug == "ring-commit":
        misses = list(map(len, data["lost"](*args)))
        return misses[0], sum(misses), misses[-1]
    if slug == "canary-clusters":
        return data["simulate"](*args)
    if slug == "window-risk":
        return data["coverage"](*args)
    if slug == "case-weight":
        return data["audit"](*args)
    if slug == "weight-stream":
        n, ms = args
        return data["load"](1, ms), data["load"](n, ms), 8+n*ms/1000
    if slug == "batch-roof":
        return data["bounds"](*args)[:3]
    if slug == "kv-blocks":
        block, n = args
        return data["ledger"]([15, 16, n], block)[1:]
    if slug == "scale-error":
        bits, maximum = args

        def gap(values):
            (x, y), _ = data["quant"](values, bits)
            return (y-x)*max(values)/(2**(bits-1)-1)

        return .02, gap([.44, .46, maximum]), gap([.44, .46])
    if slug == "batch-queue":
        n, extra = args
        lengths = [n, 2, 2, 2]
        return 10*data["run"](lengths, False)[1], (10+extra)*data["run"](lengths, True)[1]
    if slug == "deadline-audit":
        _, ok, timely, lost = data["report"]([120]*96 + [800]*3 + [2000], *args)
        return ok, timely, lost
    if slug == "restart-drill":
        steps, saved, fault = args
        # Replay just the logical step numbers. The multi-process script is a separate test.
        return saved, len(range(saved, fault)), len(range(fault, steps))
    if slug == "voice-replay":
        frame, detect, queued = args
        heard = data["heard"]
        heard.__globals__.update(f=frame, detect=detect, queued=queued)
        start, after = heard(100, 600, 1433)
        cursor, _, _ = data["receiver"](data["data"], 8)
        return start, after, (8-cursor)*frame
    if slug == "judge-panel":
        k, = args
        table = data["table"]
        any_hit = data["coverage"]

        def all_hit(seq, k):
            return comb(seq.count("1"), k) / comb(4, k)

        return [100*sum(metric(r[i], k) for r in table)/len(table)
                for metric in (any_hit, all_hit) for i in (1, 2)]
    if slug == "gradient-buckets":
        return [data["trace"](size, *args)[-1][2] for size in (1, 2, 4)]
    if slug == "rack-survival":
        return data["survival"](*args)
    if slug == "residual-sampling":
        a, b = args
        _, tv = data["compare"](a, b)
        return min(a, 60)+min(b, 30)+min(100-a-b, 10), tv, 0
    if slug == "frame-backlog":
        return [data["replay"](*args, mode)[1] for mode in (False, True)]
    if slug == "agent-bounds":
        n, rate, goal = args
        wins = n*rate//5
        low, high, _ = data["bounds"](wins, n-wins, goal)
        return low, high, 68+goal
    if slug == "replay-key":
        writes, replies = data["replay"](*args)
        return args[1]+1, len(writes), len(replies)
    raise ValueError(f"缺少参数实验的参考值 {slug}")


def check_index(page, base):
    page.goto(f"{base}/project/")
    expect(page.locator(".atlas-nav, [data-experiment], #labs, #capstones")).to_have_count(0)
    expect(page.locator("main .topic-card, main [download], main [data-experiment]")).to_have_count(0)
    topics = [f"{base}/book/ai-servers/", f"{base}/book/llm-inference/"]
    found = {}
    for url, count, lab_count in zip(topics, (52, 144), (8, 17)):
        page.goto(url)
        expect(page.locator("[data-rs-link]")).to_have_count(count)
        cards = page.locator("[data-experiment]:visible")
        expect(cards).to_have_count(lab_count)
        found.update(cards.evaluate_all("cards => cards.map(c => [c.dataset.experiment, c.getAttribute('href')])"))
    assert sorted(found) == sorted(p.stem for p in PROJECTS.glob("*/labs/*/*.py"))
    for panel, selector in (("labs", "[data-lab]"), ("capstones", "[data-cap]")):
        page.goto(f"{base}/book/#{panel}")
        expect(page.locator(f"#{panel} {selector}").first).to_be_visible()
    page.goto(f"{base}/book/llm-inference/#bench")
    card = page.locator('[data-experiment="ring-commit"]')
    card.tap()
    page.locator("[data-finish]").tap()
    page.go_back()
    expect(card).to_be_visible()
    expect(card).to_have_class(re.compile(r"\bcomplete\b"))
    return found


def check(page, base):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    links = check_index(page, base)
    totals = {}
    for path in sorted(PROJECTS.glob("*/labs/*/*.py")):
        slug = path.stem
        page.goto(base + links[slug])
        quiz = page.locator(".prediction")
        expect(quiz).to_be_visible()
        correct = int(quiz.get_attribute("data-answer"))
        quiz.locator("button").nth(1 - correct).tap()
        expect(quiz.locator("p")).to_be_visible()
        quiz.locator("button").nth(correct).tap()
        expect(quiz.locator("strong")).to_have_text("判断正确。")
        quiz.locator("a").tap()
        if not page.locator("[data-bench]").count():
            expect(page.locator(".fig:target")).to_be_visible()
            continue
        expect(page.locator("#lab-run:target .bench-mark").first).to_be_visible()
        page.locator(".bench-heading button").tap()
        box = page.locator("[data-bench]")
        box.locator(".bench-plot b").first.wait_for()
        download = page.locator(".lab-tools a[download]").get_attribute("href")
        assert page.request.get(base + download).body() == path.read_bytes(), slug
        with patch("sys.argv", [str(path)]), redirect_stdout(io.StringIO()):
            data = {} if slug == "restart-drill" else runpy.run_path(str(path))
        rows = box.evaluate("""box => {
          const inputs = [...box.querySelectorAll('select')], rows = [];
          const snapshot = () => [...box.querySelectorAll('.bench-plot b')].map(b=>parseFloat(b.textContent));
          const before = snapshot();
          box.querySelector('.bench-baseline button').click();
          function test(i) {
            if (i < inputs.length) {
              for (const option of inputs[i].options) {
                inputs[i].value = option.value;
                test(i+1);
              }
              return;
            }
            inputs[0].dispatchEvent(new Event('change',{bubbles:true}));
            for (const tick of box.querySelectorAll('.bench-plot i')) {
              const size = parseFloat(tick.style.width || tick.style.left);
              if (!(size >= 0 && size <= 100)) throw Error('柱形图或基线超出范围');
            }
            if (box.querySelectorAll('.bench-mark').length !== before.length) throw Error('基线缺失');
            rows.push([inputs.map(s=>Number(s.value)), snapshot()]);
          }
          test(0);
          box.querySelector('.bench-heading button').click();
          if (JSON.stringify(before)!==JSON.stringify(snapshot()) || box.querySelector('.bench-mark'))
            throw Error('恢复默认值失败');
          return rows;
        }""")
        tolerance = .0000051 if slug in {"scale-error", "attention-shards"} else .000501
        for args, values in rows:
            expected = reference(slug, data, args)
            assert len(values) == len(expected) and all(
                abs(a-b) < tolerance for a, b in zip(values, expected)
            ), (slug, args, expected, values)
        assert rows and not errors, (slug, errors)
        totals[slug] = len(rows)
    assert totals, "请先构建站点"
    print(f"{len(totals)} 个参数实验，{sum(totals.values())} 组输入全部一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    with sync_playwright() as api:
        browser = api.webkit.launch()
        try:
            phone = browser.new_page(**api.devices["iPhone 13"], reduced_motion="reduce")
            check(phone, parser.parse_args().url.rstrip("/"))
        finally:
            browser.close()
