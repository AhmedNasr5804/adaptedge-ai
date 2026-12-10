"""Capture proposal screenshots from the demo build (same files as the GitHub Pages site).
Usage: python scripts/screenshots.py [base_url]   (default http://127.0.0.1:8000/)"""
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/"
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
log = {}
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    pg.goto(BASE)
    pg.wait_for_function("document.getElementById('status').textContent.startsWith('Ready')", timeout=300000)
    # 1. control center: defective board under blur + low light -> agent decision with bilingual explanation
    pg.click(".thumbs img[data-i='7']")
    pg.evaluate("""() => { for (const [id, v] of [['s-blur', 2], ['s-dark', 0.4]]) { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event('input')); } }""")
    pg.wait_for_timeout(600)
    pg.click("#run")
    pg.wait_for_function("document.getElementById('verdict').textContent !== '—' && !document.getElementById('run').disabled", timeout=60000)
    pg.wait_for_timeout(1500)
    pg.screenshot(path=str(OUT / "demo_control_center.png"))
    log["control_center"] = pg.evaluate("({verdict: document.getElementById('verdict').textContent, codes: document.getElementById('codes').innerText})")
    # 2. production line: 10 boards, each routed by a live inspection
    pg.click("[data-tab=line]")
    pg.click("#line-start")
    pg.wait_for_function("document.getElementById('line-stat').textContent.startsWith('Done')", timeout=120000)
    pg.wait_for_timeout(800)
    pg.screenshot(path=str(OUT / "demo_production_line.png"))
    log["production_line"] = pg.evaluate("document.getElementById('line-stat').textContent")
    # 3. results tab: sealed test split
    pg.click("[data-tab=results]")
    pg.wait_for_timeout(1200)
    pg.screenshot(path=str(OUT / "demo_results.png"))
    b.close()
(OUT / "screenshots_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(log, ensure_ascii=False))
