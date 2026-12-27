"""Capture UI screenshots with headless Chromium."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5174/"

with sync_playwright() as p:
    browser = p.chromium.launch(args=[
        "--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl",
        "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader",
    ])
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(URL)
    page.wait_for_selector("text=Weld path")
    page.wait_for_timeout(5000)

    # Run into the corner arc so the torch is on the seam and the bead is lit.
    page.get_by_role("button", name="8x").click()
    page.get_by_role("button", name="Play").click()
    page.wait_for_timeout(3900)
    page.get_by_role("button", name="Pause").click()
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / "digital-twin-3d.png"))

    page.get_by_text("Segments", exact=True).click()
    page.locator("tbody tr").nth(3).click()
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / "path-planner.png"))

    page.get_by_text("Program export", exact=True).click()
    page.get_by_role("button", name="RAPID (ABB)").click()
    page.wait_for_selector("text=ArcLStart")
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / "program-export.png"))
    print("errors:", errors)
    browser.close()
