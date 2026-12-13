"""Offline verification, independent of the training environment."""
from pathlib import Path
from statistics import median
import sys,time
from playwright.sync_api import sync_playwright

def check(browser,path,save=False):
    page=browser.new_page(offline=True)
    errors=[]
    page.on("pageerror",lambda err:errors.append(str(err)))
    page.on("request",lambda req:errors.append(req.url[:100]) if req.url.startswith(("http:","https:")) else None)
    page.set_default_timeout(5000)
    times=[]
    for i in range(5):
        start=time.perf_counter()
        page.goto(path.resolve().as_uri())
        page.wait_for_selector("#trend .main-svg")
        times.append(time.perf_counter()-start)
    public=path.stem in ("public","report")
    print(path,round(median(times),3),errors,flush=True)
    assert path.stat().st_size< (8000000 if public else 35000000)
    nav=page.locator("nav button")
    assert nav.count()==8
    for width,height in [(1366,768),(1920,1080),(390,844)]:
        page.set_viewport_size(dict(width=width,height=height))
        for i in range(8):
            nav.nth(i).click()
            if i==0:
                page.select_option("#metric",index=1)
                page.select_option("#metric",index=0)
            if i==1:
                page.select_option("#dataset",index=1)
                page.select_option("#pair",index=1)
                page.select_option("#dataset",index=0)
                page.select_option("#pair",index=0)
            if i==2:
                for k in range(4):
                    page.locator("#groups button").nth(k).click()
                    assert page.locator("#case tr").count()>1
                page.fill("#search","__none__")
                assert page.locator("#sample option").count()==0
                page.fill("#search","")
                page.locator("#groups button").nth(1).click()
            if i==5 and page.locator("#dim").count():
                page.select_option("#dim",index=1)
                assert page.locator("#conf .main-svg").count()
            if i==6 and page.locator("#vf").count():
                page.select_option("#vf",index=1)
                assert page.locator("#vc img").count()==2
            if save and public and width==1366 and i in [0,2,5,6]:
                page.screenshot(path=f"artifacts/validation/screen{i}.png")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),(width,i)
            assert not errors,errors
    page.close()


if __name__=="__main__":
    with sync_playwright() as p:
        for channel in (["chromium"] if "--ci" in sys.argv else ["chrome","msedge"]):
            browser=p.chromium.launch(channel=channel,headless=True)
            for path in ([Path("docs/report.html")] if "--ci" in sys.argv else sorted(Path("artifacts/reports").glob("*.html"))):
                print(channel,flush=True)
                check(browser,path,channel=="chrome")
            browser.close()
