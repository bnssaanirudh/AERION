"""Run directly after installing Playwright and Chromium."""
import os
import subprocess
import sys
from playwright.sync_api import sync_playwright

save_shots = os.environ.get("AERION_SCREENSHOTS", "0") == "1"
server = subprocess.Popen([sys.executable, "-m", "aerion.dashboard"], stdout=subprocess.PIPE, text=True)
try:
    assert server.stdout.readline().strip() == "http://127.0.0.1:9126"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto("http://127.0.0.1:9126")
        page.wait_for_selector("#model-table tbody tr", timeout=15000)
        page.wait_for_selector("#net-table tbody tr", timeout=15000)
        page.wait_for_selector("#dev-table tbody tr", timeout=15000)
        assert page.locator("#cm-container .cm-cell").count() == 36
        for width, scenario in [(1200, "drop_ack"), (390, "clean")]:
            page.set_viewport_size({"width": width, "height": 850})
            page.select_option("select", scenario)
            page.click("button")
            page.wait_for_selector('#state:text("Complete")', timeout=30000)
            print(page.inner_text(".stats"))
            assert page.locator("i").count() == 24
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            assert page.inner_text("#inferred") == "24"
            if scenario == "drop_ack":
                assert page.inner_text("#duplicates") == "24"
            if save_shots:
                shot = "dashboard_desktop.png" if width >= 1000 else "dashboard_mobile.png"
                page.screenshot(path=shot, full_page=True)
        assert page.locator("#history-table tbody tr").count() == 2
        browser.close()
finally:
    server.terminate()
    server.wait()
