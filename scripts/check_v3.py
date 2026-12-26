"""Browser acceptance. No job submission."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def test(p, channel, offline):
    browser = p.chromium.launch(channel=channel)
    errors = []
    page = browser.new_page(offline=offline, viewport={"width": 1440, "height": 940})
    page.add_init_script("try{localStorage.setItem('evalflow-lang','zh')}catch(e){}")
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    if offline:
        page.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith("http") else None,
        )
    url = (
        Path("artifacts/v3/fixture-v3/index.html" if "--fixture" in sys.argv else "artifacts/v3/public/index.html").resolve().as_uri()
        if offline
        else "http://127.0.0.1:8787"
    )
    page.goto(url)

    def click(label):
        page.get_by_text(label, exact=True).first.click(timeout=12000)

    def check_layout():
        for width in [390, 900, 1366, 2097, 2560, 1440]:
            page.set_viewport_size({"width": width, "height": 940})
            page.wait_for_timeout(350)
            delta = page.evaluate("""() => {
                const content = document.querySelector("main > .line").getBoundingClientRect();
                const sidebar = matchMedia("(min-width: 901px)").matches
                    ? document.querySelector("nav").getBoundingClientRect().right : 0;
                return (content.left - sidebar) - (document.documentElement.clientWidth - content.right);
            }""")
            assert abs(delta) <= 1, (channel, page.url, width, delta)
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth+1"
            ), (channel, page.url, width)

    page.locator(".grid section").first.wait_for()
    check_layout()
    if channel == "chrome":
        page.wait_for_timeout(600)
        page.screenshot(
            path="artifacts/v3/" + ("offline" if offline else "workbench") + ".png"
        )
        if not offline:
            page.add_style_tag(
                content=".recent,.health,main>.line>select,main>a{display:none} header small{visibility:hidden}"
            )
            page.screenshot(path="artifacts/v3/home-public.png")
    page.locator(".grid section").first.click()
    page.locator("table").first.wait_for()
    check_layout()
    if offline:
        click("实验报告")
        page.locator(".patterns").first.wait_for()
        check_layout()
    else:
        click("查看三阶段轨迹")
        page.locator(".patterns button").nth(6).click()
        page.get_by_text("匹配 49 道题", exact=False).first.wait_for()
        page.reload()
        page.locator("table").first.wait_for()
        assert "code=101" in page.url
        check_layout()
        click("资源管理")
        page.locator("textarea").fill('{"id":"broken"}')
        click("检查数据")
        page.locator(".negative").first.wait_for()
        check_layout()
        click("新建评测")
        click("预览自定义实验")
        page.get_by_text("提交自定义实验", exact=True).wait_for()
        check_layout()
        click("运行中心")
        check_layout()
        click("实验报告")
        check_layout()
    assert not errors, errors
    # English pass: the default language changed across v4.2.x, so do not
    # rely on it. Sweep every view by position, asserting no errors or overflow.
    en = browser.new_page(offline=offline, viewport={"width": 1440, "height": 940})
    en.add_init_script("try{localStorage.setItem('evalflow-lang','en')}catch(e){}")
    en.on("pageerror", lambda exc: errors.append(str(exc)))
    if offline:
        en.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith("http") else None,
        )
    en.goto(url)
    en.locator("nav button").first.wait_for()
    nav = en.locator("nav button")
    for i in range(nav.count()):
        nav.nth(i).click()
        en.wait_for_timeout(400)
        assert en.evaluate(
            "document.documentElement.scrollWidth<=innerWidth+1"
        ), (channel, "en", en.url)
    assert not errors, errors
    print(channel, offline, "OK", flush=True)
    browser.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        for channel in (
            ["chrome", "msedge"] if sys.platform == "win32" else ["chromium"]
        ):
            test(p, channel, "--offline" in sys.argv)
