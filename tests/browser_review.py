"""Exercise the actual report in Chromium and capture screenshots for review."""
from pathlib import Path
import base64,json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"results/operations"
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto((out/"index.html").as_uri())
    assert "How far ahead" in page.locator("h1").inner_text()
    assert page.locator("#sourceStatus").inner_text()=="Verified historical source"
    def shot(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=str(out/(name+".jpg")),type="jpeg",quality=86,full_page=True)
    assert page.locator(".bar-values small").count()>0
    shot("forecast-desktop")
    page.get_by_role("button",name="24h",exact=True).click()
    assert page.locator('[data-h="24"]').get_attribute("aria-pressed")=="true"
    page.select_option("#model","boosted")
    assert page.locator("#model").input_value()=="boosted"
    page.select_option("#cohort","test")
    assert page.locator("#cohort").input_value()=="test"
    if page.locator("#hour").count():
        before=page.locator("#hourdetail").inner_text()
        page.locator("#hour").focus();page.keyboard.press("End")
        if int(page.locator("#hour").get_attribute("max"))>0:assert before!=page.locator("#hourdetail").inner_text()
    page.locator("#cohort").blur()
    page.locator("#hour").blur() if page.locator("#hour").count() else None
    shot("forecast-24h")
    page.locator('[data-tab="transfer"]').click()
    assert "travel between stations" in page.locator("h1").inner_text()
    page.get_by_role("button",name="71",exact=True).click()
    assert page.locator('[data-seed="71"]').get_attribute("aria-pressed")=="true"
    shot("transfer-desktop")
    page.locator('[data-tab="operating"]').click()
    assert "recorded energy" in page.locator("h1").inner_text()
    page.locator('[data-mode="nonzero"]').click()
    assert page.locator('[data-mode="nonzero"]').get_attribute("aria-pressed")=="true"
    if page.locator("[data-cell]").count():
        cell=page.locator("[data-cell]").last
        key=cell.get_attribute("data-cell");cell.click()
        assert page.locator('[data-cell="'+key+'"]').get_attribute("aria-pressed")=="true"
    assert "Minimum 20 per cell" in page.locator(".stats").inner_text()
    shot("operating-desktop")
    page.locator('[data-tab="methods"]').click()
    assert "Read the experiment" in page.locator("h1").inner_text()
    with page.expect_download() as dl:page.locator("#download").click()
    assert dl.value.suggested_filename=="energy-operations-summary.json"
    page.set_viewport_size({"width":390,"height":844})
    page.locator('[data-tab="forecast"]').click()
    page.get_by_role("button",name="6h",exact=True).click()
    assert page.locator("section.panel:visible").count()==1
    shot("forecast-mobile")
    page.locator('[data-panel="1"]').click()
    assert page.locator("section.panel:visible h2").inner_text()=="Model comparison"
    shot("forecast-mobile-models")
    page.locator('[data-panel="3"]').click()
    assert "Coverage" in page.locator("section.panel:visible h2").inner_text()
    page.locator('[data-tab="operating"]').click()
    assert page.locator("section.panel:visible").count()==1
    shot("operating-mobile")
    page.locator('[data-panel="1"]').click()
    assert "Association" in page.locator("section.panel:visible h2").inner_text()
    assert not errors,errors
    recorded=ROOT/"operations/report-data.js"
    if recorded.is_file():
        saved=json.loads(recorded.read_text().removeprefix("window.ENERGY_REPORT=").strip().removesuffix(";"))
        fresh=json.loads((out/"summary.json").read_text())
        for key in ["schema","source_verified","source_blob","rows","stations","common_n","test_rows"]:
            assert saved[key]==fresh[key]
        for a,b in zip(saved["forecasts"],fresh["forecasts"]):
            assert a["hours"]==b["hours"] and a["test_n"]==b["test_n"]
            if saved["versions"]==fresh["versions"]:
                assert a["selected"]==b["selected"]
                for model in a["common"]:
                    assert abs(a["common"][model]["rmse"]-b["common"][model]["rmse"])<1e-6
        page.set_viewport_size({"width":1440,"height":1000})
        page.goto((ROOT/"operations/index.html").as_uri())
        assert "How far ahead" in page.locator("h1").inner_text()
        assert "1,733" in page.locator(".stats").inner_text()
        page.locator('[data-tab="operating"]').click()
        assert "Operating matrix" in page.locator("h2").first.inner_text()
        assert not errors,errors
        print("Recorded offline report and aggregate snapshot verified.")
    browser.close()
for f in sorted(out.glob("*.jpg")):
    raw=base64.b64encode(f.read_bytes()).decode()
    for i in range(0,len(raw),6000):print(f"SHOT_{f.stem}_{i//6000} "+raw[i:i+6000],flush=True)
raw=base64.b64encode((out/"report-data.js").read_bytes()).decode()
for i in range(0,len(raw),6000):print(f"REPORT_DATA_{i//6000} "+raw[i:i+6000],flush=True)
print("Browser checks passed: horizon, model, cohort, hourly navigation, station split, mode filter, heatmap cells, download, mobile detail panels and overflow.",flush=True)
