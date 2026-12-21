"""Headless browser check of the dashboard and the interactive map (needs playwright + chromium:
`pip install playwright && python -m playwright install chromium`).

    python scripts/check_html.py

Checks: no JavaScript errors; the dashboard's dropdowns change the plots (2 approaches x 2 dates);
every map layer toggles. Screenshots -> results/figures/_checks/ (gitignored).
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG = REPO_ROOT / "results" / "figures"
OUT = FIG / "_checks"


def collect_errors(page, errors):
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))


def check_dashboard(browser):
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    errors, report = [], {"views": []}
    collect_errors(page, errors)
    page.goto((FIG / "dashboard.html").as_uri())
    page.wait_for_selector("#a .main-svg", timeout=30000)
    approaches = page.eval_on_selector_all("#appr option", "els => els.map(e => e.value)")
    report["n_approaches"] = len(approaches)
    seen = set()
    for aid in [approaches[0], approaches[len(approaches) // 2]]:
        page.select_option("#appr", aid)
        dates = page.eval_on_selector_all("#date option", "els => els.map(e => e.value)")
        for date in [dates[1], dates[-2]]:
            page.select_option("#date", date)
            page.wait_for_timeout(400)
            state = page.evaluate("""() => {
                const a = document.getElementById('a'), c = document.getElementById('c');
                return {title_a: a.layout.title.text, title_c: c.layout.title.text,
                        traces_a: a.data.length, traces_c: c.data.length,
                        first_y: a.data[0].y.slice(20, 24), hidden: (a.layout.shapes || []).length,
                        map_sel: document.getElementById('map').data[2].text[0]}; }""")
            ok = aid in state["title_a"] and date in state["title_a"] and state["map_sel"] == aid
            sig = json.dumps(state["first_y"]) + state["title_a"]
            report["views"].append({"approach": aid, "date": date, "titles_match": ok,
                                    "traces_A": state["traces_a"], "traces_C": state["traces_c"],
                                    "hidden_bins": state["hidden"], "changed": sig not in seen})
            seen.add(sig)
            page.screenshot(path=str(OUT / f"dashboard_{aid}_{date}.png"), full_page=True)
    report["errors"] = errors
    report["ok"] = not errors and all(v["titles_match"] and v["changed"] for v in report["views"])
    page.close()
    return report


def check_map(browser):
    page = browser.new_page(viewport={"width": 1300, "height": 950})
    errors, report = [], {"layers": []}
    collect_errors(page, errors)
    page.goto((FIG / "representations" / "map_interactive.html").as_uri())
    page.wait_for_selector(".leaflet-control-layers", timeout=30000)
    page.wait_for_timeout(1500)
    count = "() => document.querySelectorAll('.leaflet-overlay-pane path, .leaflet-overlay-pane circle').length"
    labels = page.eval_on_selector_all(".leaflet-control-layers-overlays label",
                                       "els => els.map(e => e.innerText.trim())")
    page.screenshot(path=str(OUT / "map_initial.png"))
    for i, lab in enumerate(labels):
        box = page.locator(".leaflet-control-layers-overlays input").nth(i)
        before, was = page.evaluate(count), box.is_checked()
        box.click()
        page.wait_for_timeout(500)
        after = page.evaluate(count)
        box.click()  # restore
        page.wait_for_timeout(300)
        restored = page.evaluate(count)
        report["layers"].append({"layer": lab, "initially_on": was, "shapes_before": before,
                                 "shapes_after_toggle": after, "restored": restored == before,
                                 "toggles": after != before})
    grid_i = next(i for i, lab in enumerate(labels) if "grid" in lab)
    page.locator(".leaflet-control-layers-overlays input").nth(grid_i).click()  # grid on
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT / "map_with_grid.png"))
    page.locator(".leaflet-interactive").first.click(force=True)
    page.wait_for_timeout(500)
    report["popup_opens"] = page.locator(".leaflet-popup-content").count() > 0
    report["tile_images"] = page.evaluate("() => [...document.querySelectorAll('.leaflet-tile')].filter(t => t.complete && t.naturalWidth > 0).length")
    js_errors = [e for e in errors if "Failed to load resource" not in e]
    report["errors"] = js_errors
    report["resource_errors"] = len(errors) - len(js_errors)
    report["ok"] = not js_errors and all(l["toggles"] and l["restored"] for l in report["layers"])
    page.close()
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        res = {"dashboard": check_dashboard(browser), "map": check_map(browser)}
        browser.close()
    print(json.dumps(res, indent=2))
    sys.exit(0 if all(r["ok"] for r in res.values()) else 1)


if __name__ == "__main__":
    main()
