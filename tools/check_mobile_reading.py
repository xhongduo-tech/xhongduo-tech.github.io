"""在已启动的站点上用 WebKit 模拟手机阅读。"""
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
    if kind == "figure":
        dialog.get_by_role("button", name="放大", exact=True).tap()
        viewport = dialog.locator(".media-viewport")
        viewport.evaluate("""v => new Promise(resolve => {
          v.addEventListener('scroll', () => requestAnimationFrame(() => resolve(true)), {once:true});
          v.scrollTo(v.scrollWidth*.37,v.scrollHeight*.23);
        })""")
        point = """v => {
          const s = v.querySelector('.media-sheet').getBoundingClientRect(), r = v.getBoundingClientRect();
          return [(r.x+r.width/2-s.x)/s.width, (r.y+r.height/2-s.y)/s.height];
        }"""
        before = viewport.evaluate(point)
        for width, height in [(844, 390), (320, 568)]:
            screen(page, width, height)
            page.wait_for_function(f"""before => {{
              const v = document.querySelector('.media-viewport');
              const after = ({point})(v);
              return after.every((n,i) => Math.abs(n-before[i]) < .02);
            }}""", arg=before, timeout=4000)
    dialog.get_by_role("button", name="关闭", exact=True).tap()
    expect(dialog).to_have_count(0)
    if kind != "figure":
        assert abs(y - page.evaluate("scrollY")) < 4, f"{kind} 关闭后偏离了正文位置"


def keyboard(page):
    """模拟 iOS 键盘挤压可视区域，确认中文候选词和收起键盘不改变搜索结果。"""
    page.locator("#open-search").tap()
    query = page.locator("#search-input")
    query.fill("KV cache")
    first = page.locator("#search-results a").first
    expect(first).to_be_visible(timeout=20000)
    target = first.get_attribute("href")
    query.evaluate("""el => {
      el.dispatchEvent(new CompositionEvent('compositionstart'));
      el.value = 'zhuyi';
      el.dispatchEvent(new InputEvent('input', {isComposing:true, bubbles:true}));
      el.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true,isComposing:true}));
    }""")
    expect(first).to_have_attribute("href", target)
    expect(query).to_be_focused()
    query.evaluate("""el => {
      el.value = '注意力';
      el.dispatchEvent(new CompositionEvent('compositionend'));
      Object.defineProperty(visualViewport,'height',{value:122,configurable:true});
      visualViewport.dispatchEvent(new Event('resize'));
    }""")
    expect(page.locator("#search-results a mark").first).to_have_text("注意力")
    expect(page.locator("#hide-keyboard")).to_be_visible()
    results = page.locator("#search-results").bounding_box()
    assert results["height"] >= 44 and results["y"] + results["height"] <= 122, results
    query.press("Enter")
    expect(query).not_to_be_focused()
    expect(query).to_have_value("注意力")
    page.evaluate("""() => {
      delete visualViewport.height;
      visualViewport.dispatchEvent(new Event('resize'));
    }""")
    expect(page.locator("#hide-keyboard")).not_to_be_visible()
    page.locator("#search-close").tap()


def check_bookshelf(page, base):
    page.goto(base + "/book/#advanced")
    screen(page, 390, 844)
    expect(page.locator(".shelf-books [data-vol] .binding")).to_have_count(5)
    titles = page.locator(".shelf-books .binding").count()
    sections = page.locator(".book-volume .written-link").count()
    engineering = (("ai-servers", 13, 52), ("llm-inference", 29, 144))
    expect(page.locator(".library-cover li strong")).to_have_text([
        str(titles), str(page.locator(".shelf-books").count()),
        f"{sections + sum(n for _, _, n in engineering):,}"
    ])
    for volume in range(1, 6):
        cover = page.locator(f'.open-title[data-book-key="vol-{volume}"]')
        cover.tap()
        expect(page.locator(".layout[data-chapter]")).to_have_attribute("data-volume", str(volume))
        expect(page.locator(".sidebar .volume-head")).to_have_count(1)
        page.go_back()
        expect(cover).to_be_visible()
    for slug, chapters, total in engineering:
        link = page.locator(f'.shelf-books [data-topic="{slug}"]')
        expect(link.locator(".shelf-caption")).to_contain_text(f"{chapters} 章")
        link.locator(".open-title").tap()
        expect(page.locator(".engineering")).to_have_attribute("data-rs-topic", slug)
        page.locator(".book-question summary").tap()
        expect(page.locator(".book-question details p")).to_be_visible()
        page.go_back()
        link.locator(".shelf-caption").tap()
        expect(page.locator(f'.topic-intro [data-design="{slug}"]')).to_be_visible()
        expect(page.locator(".rs-group")).to_have_count(chapters)
        expect(page.locator(".rs-row")).to_have_count(total)
        page.locator(".rs-group").nth(1).locator(".rs-row").nth(1).tap()
        expect(page.locator(".engineering")).to_have_attribute("data-book-chapter", "2")
        expect(page.locator("#s-2")).to_be_in_viewport()
        page.goto(base + "/book/")
        for target in (link.locator(".open-title"), page.locator("#start")):
            expect(target).to_have_attribute("href", f"/book/{slug}/chapter-2/#s-2")
    expect(page.locator(".atlas-nav, #cases, #advanced, #frontiers, #verified")).to_have_count(0)
    expect(page.locator("#toc")).to_be_hidden()
    page.locator('.shelf-books a[href="#vol-3"]').tap()
    expect(page.locator(".book-volume:visible h2")).to_have_text("训练与对齐")
    expect(page.locator('#vol-3 .directory-cover [data-design="3"]')).to_be_visible()
    page.locator("#toc-search").fill("8.13")
    expect(page.locator('[data-chapter="8-13"]')).to_be_visible()
    page.locator(".back-shelf").tap()
    expect(page.locator("#shelf")).to_be_visible()
    page.locator('.shelf-heading a[href="#toc"]').tap()
    expect(page.locator(".book-volume:visible")).to_have_count(5)


def check_editions(page, base):
    """切换导出范围不应开始排版。带分卷的发布版和纯 HTML 预览都要可用。"""
    files = page.request.get(base + "/editions.json").json()
    page.goto(base + "/book/#toc")
    screen(page, 320, 568)
    volumes = page.locator("[data-pdf-volume]")
    assert volumes.count()
    for link in volumes.all():
        v = link.get_attribute("data-pdf-volume")
        name = f"llm-book-vol-{v}.pdf"
        if name in files:
            expect(link).to_have_attribute("download", f"LLM-全书-卷{v}.pdf")
            assert link.get_attribute("href").endswith("/" + name)
        assert link.bounding_box()["height"] >= 44
    page.goto(base + "/book/pdf/?choose=1")
    expect(page.locator("#pdf-status")).to_have_text("请选择需要的范围。")
    scope = page.locator("#pdf-scope")
    for value, file in [("all=1", "llm-book.pdf"), ("v=1", "llm-book-vol-1.pdf")]:
        scope.select_option(value)
        expect(page.locator("#pdf-units .pdf-unit")).to_have_count(0)
        if file in files:
            expect(page.locator("#pdf-save")).to_be_visible()
            assert page.locator("#pdf-save").get_attribute("href").endswith("/" + file)
        else:
            expect(page.locator("#pdf-go")).to_be_enabled()
    screen(page, 844, 390)
    scope.select_option("c=1-1")
    expect(page.locator("#pdf-go")).to_be_visible()
    expect(page.locator("#pdf-save")).not_to_be_visible()
    screen(page, 320, 568)
    assert scope.bounding_box()["height"] >= 44
    page.locator("#pdf-go").tap()
    page.wait_for_function("window.__pdfReady === true", timeout=60000)
    expect(page.locator("#u-1-1-s1")).to_be_attached()
    screen(page, 320, 568)


def check_vector(page):
    """横竖屏切换后，箭头命中区与图形同步，滑块值和坐标一致。"""
    vector = page.locator(".fig[data-widget=vec2d]").first
    handle = vector.locator(".vector-hit")
    expect(handle).to_have_css("touch-action", "pinch-zoom")
    for width, height in [(844, 390), (320, 568)]:
        screen(page, width, height)
        vector.locator(".vector-plot").evaluate(
            "el => el.scrollIntoView({block:'center',behavior:'instant'})"
        )
        point = handle.bounding_box()
        assert point["width"] >= 44 and point["height"] >= 44
        x, y = point["x"] + point["width"]/2, point["y"] + point["height"]/2
        tip = vector.locator(".handle").bounding_box()
        assert abs(tip["x"] + tip["width"]/2 - x) < 1
        assert abs(tip["y"] + tip["height"]/2 - y) < 1
        step = vector.locator("svg.wsvg").evaluate("el => el.getScreenCTM().a * 34")
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x - step, y + step, steps=6)
        page.mouse.up()
        expect(vector.locator(".handle.drag")).to_have_count(0)
    expect(vector.locator("input[type=range]").nth(0)).to_have_value("1")
    expect(vector.locator("input[type=range]").nth(1)).to_have_value("0")


def show_paper_bar(page):
    bar = page.locator("#paper-bar")
    if not bar.evaluate("el => el.getBoundingClientRect().top >= 0"):
        page.locator("#paper-handle").tap()
    expect(bar).to_be_in_viewport(ratio=0.99)
    assert bar.evaluate("el => el.scrollWidth <= el.clientWidth + 1")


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
    check_vector(page)
    screen(page, 932, 430)
    expect(page.locator(".layout > .sidebar")).to_be_hidden()
    page.locator("#reading-menu").tap()
    expect(page.locator("#reading-nav .sidebar")).to_be_visible()
    page.locator("#reading-nav [data-dismiss]").tap()
    page.goto(base + "/book/5-3/s2/")
    screen(page, 320, 568)
    inspect_media(page, ".math-display.is-wide", "math")

    # 在同一帧内重排和跳转，旋转前的阅读位置不能覆盖新选择的批注。
    page.goto(base + "/article/D14-1162/#note-2")
    screen(page, 390, 844)
    expect(page.locator('.annotation[data-id="2"]')).to_be_in_viewport()
    page.evaluate("""async () => {
      const pane = document.querySelector('.annotation-scroll');
      const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
      await frame();
      await frame();
      pane.style.width = '320px';
      document.querySelector('.annotation[data-id="8"] .pin').click();
      await frame();
      await frame();
    }""")
    expect(page.locator('.annotation[data-id="8"][aria-current=true]')).to_be_in_viewport()
    expect(page.locator("#page-num")).to_have_value("9")

    # 原文连续跨页时批注跟随，反向滚动批注时不能把读者拉回去。
    viewer = page.locator("#viewer")
    expect(page.locator('#sheet[data-page="9"] canvas')).to_be_visible()
    viewer.evaluate("v => v.scrollTop = v.querySelector('[data-page=\"2\"]').offsetTop - 60")
    expect(page.locator('.pdf-sheet[data-page="1"] canvas')).to_be_in_viewport()
    expect(page.locator('#sheet[data-page="2"] canvas')).to_be_in_viewport()
    expect(page.locator('.annotation[aria-current=true][data-page="2"]')).to_be_in_viewport()
    assert page.locator(".pdf-sheet canvas").count() <= 4
    notes = page.locator(".annotation-scroll")
    position = notes.evaluate("""v => {
      const target = v.querySelector('.annotation[data-id="8"]');
      v.scrollTop += target.getBoundingClientRect().top - v.getBoundingClientRect().top - v.clientHeight*.36 + 32;
      return v.scrollTop;
    }""")
    expect(page.locator('#sheet[data-page="9"] .highlight[aria-current=true]')).to_be_in_viewport()
    expect(page.locator('.annotation[data-id="8"]')).to_have_attribute("aria-current","true")
    assert notes.evaluate("v => v.scrollTop") == position
    viewer.evaluate("v => v.scrollTop = 0")
    expect(page.locator("#page-num")).to_have_value("1")
    page.wait_for_function("document.querySelector('.annotation-scroll').scrollTop === 0")

    # 使用随站点发布的原文验证复核、算式和跨页引用，离线也能复查。
    page.goto(base + "/article/W05-0909/")
    screen(page, 320, 568)
    page.locator(".recompute summary").tap()
    expect(page.locator(".recompute dd strong")).to_have_text(["0.004", "0.012"])
    assert page.locator(".recompute").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
    page.locator(".reading-check a[data-box]").tap()
    expect(page.locator("#sheet .literal-hit")).to_be_in_viewport()
    expect(page.locator("#page-num")).to_have_value("5")
    page.goto(base + "/article/P18-1128/")
    page.locator(".reading-check a[data-box]").tap()
    expect(page.locator("#sheet .literal-hit")).to_be_in_viewport()
    screen(page, 568, 320)
    page.locator(".page-refs a").tap()
    expect(page.locator("#page-num")).to_have_value("3")
    expect(page.locator("#sheet .literal-hit")).to_have_count(0)
    expect(page.locator("#zoom")).to_have_value("1")

    # 站内 ACL 原文，覆盖 Retina 画布和横屏切回对照。
    page.goto(base + "/article/W15-3049/")
    screen(page, 390, 844)
    divider = page.locator("#paper-divider")
    expect(divider).to_be_hidden()
    expect(page.locator("#paper-bar")).not_to_be_in_viewport()
    show_paper_bar(page)
    page.locator("#paper-more").tap()
    expect(page.locator("#page-next")).to_be_in_viewport()
    assert page.locator("#paper-menu").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    page.locator("#paper-more").tap()
    page.locator('[data-pane="pdf"]').tap()
    page.wait_for_function("""() => {
      const c = document.querySelector('#sheet canvas');
      return c && c.clientWidth > 0 && c.width >= c.clientWidth * 2.9;
    }""")
    # Safari 对连续写历史记录有限额。控件立即响应，最后一次选择同步到地址。
    page.evaluate("""() => {
      for (let i=0; i<123; i++) document.getElementById(i%2 ? 'page-back' : 'page-next').click();
    }""")
    expect(page.locator("#page-num")).to_have_value("2")
    page.wait_for_function("""() => location.hash === '#page=2' &&
        document.querySelector('#sheet').dataset.stamp?.split('/')[1] === '2'""")
    screen(page, 844, 390)
    show_paper_bar(page)
    page.locator('[data-pane="both"]').tap()
    expect(page.locator("#sheet canvas")).to_be_visible()
    expect(page.locator(".annotation-scroll")).to_be_visible()
    page.wait_for_function("""() => {
      const c = document.querySelector('#sheet canvas');
      return c && c.parentElement.dataset.stamp?.split('/')[1] === '2' &&
        Math.abs(c.clientWidth-document.getElementById('viewer').clientWidth) <= 2;
    }""")

    # 横屏对照时可直接拖动分界线，松手后仍在原页，双击恢复默认比例。
    expect(divider).to_be_visible()
    box = divider.bounding_box()
    x, y = box["x"] + box["width"]/2, box["y"] + box["height"]/2
    width = viewer.bounding_box()["width"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 56, y, steps=6)
    expect(page.locator(".panes.resizing")).to_be_visible()
    page.mouse.up()
    expect(page.locator(".panes.resizing")).to_have_count(0)
    expect(page.locator('#sheet[data-page="2"] canvas')).to_be_in_viewport()
    assert abs(viewer.bounding_box()["width"] - width - 56) < 2
    divider.dblclick()
    assert abs(viewer.bounding_box()["width"] - width) < 2

    # 在原文核对数字。连续换数只留一个高亮，翻页恢复原倍率。
    screen(page, 390, 844)
    values = page.locator(".literal-lookup a")
    for value in (values.first, values.last):
        value.tap()
        expect(page.locator("#sheet .literal-hit")).to_be_in_viewport()
        expect(value).to_have_attribute("aria-current", "true")
    expect(page.locator("#page-num")).to_have_value("3")
    screen(page, 844, 390)
    expect(page.locator("#sheet .literal-hit")).to_be_in_viewport()
    show_paper_bar(page)
    page.locator("#page-back").tap()
    expect(page.locator("#sheet .literal-hit")).to_have_count(0)
    expect(page.locator("#zoom")).to_have_value("1")
    page.wait_for_function("location.hash === '#page=2'")

    # 模拟切去其他应用时收到翻页和旋转通知，回到前台只绘制最后的目标页。
    page.wait_for_function("document.querySelector('#sheet').dataset.stamp?.split('/')[1] === '2'")
    page.evaluate("""() => {
      Object.defineProperty(document, 'hidden', {value:true, configurable:true});
      document.dispatchEvent(new Event('visibilitychange'));
      document.querySelector('#page-next').click();
    }""")
    screen(page, 390, 844)
    expect(page.locator("#page-num")).to_have_value("3")
    assert page.locator("#sheet").get_attribute("data-stamp").split("/")[1] == "2"
    page.evaluate("""() => {
      delete document.hidden;
      document.dispatchEvent(new Event('visibilitychange'));
      window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted:true}));
    }""")
    page.wait_for_function("document.querySelector('#sheet').dataset.stamp?.split('/')[1] === '3'")
    expect(page.locator("#sheet canvas")).to_have_count(1)
    # 离开前不额外等待写历史，普通翻页的页码应已同步。
    assert page.url.endswith("#page=3"), page.url

    page.goto(base + "/book/llm-inference/memory-ledger/")
    screen(page, 390, 844)
    page.locator("#rs-toggle").tap()
    expect(page.locator("#rs-drawer")).to_be_visible()
    page.locator("#rs-drawer button[aria-label*=关闭]").first.tap()
    screen(page, 844, 390)
    page.locator("#open-reading").tap()
    expect(page.locator("#reading-options footer")).to_be_in_viewport()
    page.locator("#reading-options footer [data-dismiss]").tap()
    expect(page.locator("#reading-options")).not_to_be_visible()
    keyboard(page)
    page.go_back(wait_until="commit")
    expect(page.locator("#page-num")).to_have_value("3")
    page.wait_for_function("""() => location.hash === '#page=3' &&
        document.querySelector('#sheet')?.dataset.stamp?.split('/')[1] === '3'""")
    # 在原文里核对其他页的同时，正在编辑的笔记仍属于原页。
    memo = page.locator("#page-memo")
    memo.fill("第 3 页草稿")
    viewer.evaluate("v => v.scrollTop = 0")
    expect(page.locator("#page-num")).to_have_value("1")
    expect(memo).to_have_value("第 3 页草稿")
    memo.blur()
    expect(memo).to_have_value("")
    viewer.evaluate("v => v.scrollTop = v.querySelector('[data-page=\"3\"]').offsetTop")
    expect(memo).to_have_value("第 3 页草稿")
    page.go_forward(wait_until="commit")
    expect(page.locator("#rs-toggle")).to_be_visible()
    expect(page.locator("#search")).not_to_be_visible()
    page.goto(base + "/article/#route-1-practice")
    screen(page, 390, 844)
    page.evaluate("""() => {
      document.documentElement.style.fontSize = '150%';
      document.querySelector(':target').scrollIntoView({behavior:'instant'});
    }""")
    expect(page.locator("#route-1-practice details p").first).to_be_visible()
    page.wait_for_function("""() => {
      const top = document.querySelector(':target').getBoundingClientRect().top;
      return top >= document.querySelector('.topbar').getBoundingClientRect().bottom && top < innerHeight;
    }""")
    check_bookshelf(page, base)
    check_editions(page, base)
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
