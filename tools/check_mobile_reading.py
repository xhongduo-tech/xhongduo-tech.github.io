"""在已启动的站点上用 WebKit 模拟手机阅读。需联网加载 KaTeX 和 PDF.js。"""
import argparse

from playwright.sync_api import expect, sync_playwright


def screen(page, width, height):
    """横屏左右留出传感器区域，竖屏模拟顶部和主屏指示条。"""
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("""() => {
      const portrait = innerWidth < innerHeight;
      const insets = portrait ? [47,0,34,0] : [0,59,21,59];
      ['top','right','bottom','left'].forEach((key,i) =>
        document.documentElement.style.setProperty('--safe-'+key,insets[i]+'px'));
      return document.fonts.ready;
    }""")
    page.wait_for_function("""() => document.documentElement.scrollWidth <= innerWidth + 1 &&
        document.body.scrollWidth <= innerWidth + 1""")
    for button in page.locator(".topbar .tools button:visible").all():
        box = button.bounding_box()
        assert box["x"] + box["width"] <= width - (59 if width > height else 0) + 1, box


def inspect_media(page, selector, kind):
    trigger = page.locator(selector + " .media-open").first
    trigger.evaluate("el => el.scrollIntoView({block:'center',behavior:'instant'})")
    y = page.evaluate("scrollY")
    trigger.tap()
    dialog = page.locator(f'.figure-view[data-kind="{kind}"]')
    expect(dialog).to_be_visible()
    dialog.locator(".reset-zoom").tap()
    if kind in ("figure", "math"):
        box = dialog.locator(".media-viewport").bounding_box()
        for _ in range(2):
            page.touchscreen.tap(box["x"] + box["width"]/2, box["y"] + box["height"]/2)
        expect(dialog.locator(".reset-zoom")).to_have_text("200%")
    else:
        dialog.get_by_role("button", name="放大", exact=True).tap()
        expect(dialog.locator(".reset-zoom")).to_have_text("125%")
    if kind == "math":
        dialog.locator("summary").tap()
        expect(dialog.locator(".math-source code")).to_be_visible()
    dialog.get_by_role("button", name="关闭", exact=True).tap()
    expect(dialog).to_have_count(0)
    assert abs(y - page.evaluate("scrollY")) < 4, f"{kind} 关闭后偏离了正文位置"


def check(page, base):
    errors = []
    page.on("pageerror", lambda error: errors.append(f"{page.url} {error}"))
    page.goto(base + "/book/1-1/s1/")
    screen(page, 320, 568)
    wrap = page.locator(".code-wrap").first
    wrap.tap()
    expect(wrap).to_have_attribute("aria-pressed", "false")
    wrap.tap()
    expect(wrap).to_have_attribute("aria-pressed", "true")
    inspect_media(page, ".code-tools", "code")
    inspect_media(page, ".table-wrap.is-wide", "table")
    inspect_media(page, ".fig:not(.widget)", "figure")
    screen(page, 932, 430)
    expect(page.locator(".layout > .sidebar")).to_be_hidden()
    page.locator("#reading-menu").tap()
    expect(page.locator("#reading-nav .sidebar")).to_be_visible()
    page.locator("#reading-nav [data-dismiss]").tap()
    page.goto(base + "/book/5-3/s2/")
    screen(page, 320, 568)
    inspect_media(page, ".math-display.is-wide", "math")

    # 站内 ACL 原文，覆盖 Retina 画布和横屏切回对照。
    page.goto(base + "/article/W15-3049/")
    screen(page, 390, 844)
    page.locator('[data-pane="pdf"]').tap()
    page.wait_for_function("""() => {
      const c = document.querySelector('#sheet canvas');
      return c && c.clientWidth > 0 && c.width >= c.clientWidth * 2.9;
    }""")
    screen(page, 844, 390)
    page.locator('[data-pane="both"]').tap()
    expect(page.locator("#sheet canvas")).to_be_visible()
    expect(page.locator(".annotation-scroll")).to_be_visible()
    page.wait_for_function("""() => {
      const c = document.querySelector('#sheet canvas');
      return c && Math.abs(c.clientWidth-document.getElementById('viewer').clientWidth) <= 2;
    }""")

    page.goto(base + "/project/llm-inference/memory-ledger/")
    screen(page, 390, 844)
    page.locator("#rs-toggle").tap()
    expect(page.locator("#rs-drawer")).to_be_visible()
    page.locator("#rs-drawer button[aria-label*=关闭]").first.tap()
    screen(page, 844, 390)
    page.locator("#open-reading").tap()
    expect(page.locator("#reading-options footer")).to_be_in_viewport()
    page.locator("#reading-options footer [data-dismiss]").tap()
    expect(page.locator("#reading-options")).not_to_be_visible()
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.webkit.launch()
        try:
            mobile = browser.new_page(**pw.devices["iPhone 13"], reduced_motion="reduce")
            check(mobile, args.url.rstrip("/"))
            print("WebKit 手机阅读检查通过")
        finally:
            browser.close()
