"""Optional offline UI integration test using a separate Playwright environment."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True)
    page=browser.new_page(offline=True)
    errors=[]
    page.on("pageerror",lambda exc: errors.append(str(exc)))
    page.set_default_timeout(5000)
    for path in Path("artifacts/reports").glob("*.html"):
        page.goto(path.resolve().as_uri())
        assert page.locator("#groups button").count()==4
        page.select_option("#dataset",index=page.locator("#dataset option").count()-1)
        page.select_option("#pair",index=0)
        page.locator("#groups button").first.click()
        if path.stem!="public":
            assert page.locator("#case tr").count()>1
            page.fill("#search","___NoMatch___")
            assert page.locator("#sample option").count()==0
        print(path)
    for path in Path("artifacts/review").glob("*.html"):
        page.goto(path.resolve().as_uri())
        count = len(json.loads(path.with_name(path.stem+"-items.json").read_bytes()))
        assert page.locator("article").count()=={"judge":60,"vision":100,"vision-audit":count,
                                                "judge-blind":20,"judge-assisted":40}[path.stem]
        page.locator("article").first.locator("label").first.click()
        page.reload()
        assert page.locator("input:checked").count()==1
        if path.stem=="judge-blind":
            assert page.locator("[data-fill]").count()==0
        if path.stem=="judge-assisted":
            assert page.locator("[data-fill]").count()==40
            page.locator("[data-fill]").first.click()
            page.reload()
            card=page.locator("article").first
            assert card.locator("input:checked").count()==card.locator(".field").count()
        print(path)
    browser.close()
    assert not errors,errors
