import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        channel="chrome" if sys.platform == "win32" else "chromium"
    )
    offline = "--offline" in sys.argv
    page = browser.new_page(offline=offline)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if offline:
        page.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith("http") else None,
        )
    page.goto(
        Path("artifacts/v3/fixture-v2/index.html" if "--fixture" in sys.argv else "artifacts/v2/public/index.html").resolve().as_uri()
        if offline
        else "http://127.0.0.1:8787"
    )

    def click(s):
        page.get_by_text(s, exact=True).first.click(timeout=15000)

    if not offline:
        click("新建评测")
        click("预览计划")
        click("确认提交")
        page.locator("section").first.get_by_text("停止").click()
        page.reload()
        click("恢复")
        page.close()
        page = browser.new_page()
        page.goto("http://127.0.0.1:8787/#view=运行中心")
        page.locator("section").first.get_by_text("查看对照").click(timeout=240000)
    else:
        page.locator("section").first.click()
    page.locator("table").first.wait_for()
    for w in [1366, 390]:
        page.set_viewport_size(dict(width=w, height=844))
        page.wait_for_timeout(500)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    click("实验总览")
    assert not errors, errors
    print("OK", page.url)
    browser.close()
