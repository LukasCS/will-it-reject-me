"""Opens the report in Chrome and checks what a reader sees. Takes the pictures in docs/.

    python -m wirm --page-only
    python tools/see_it_run.py                                              the built page in site/
    python tools/see_it_run.py https://lukascs.github.io/will-it-reject-me/  the published page

Needs Python with Playwright and an installed Chrome. Exit code 1 when a check fails.
"""
import json
import pathlib
import sys

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(("ok   " if good else "FAIL ") + name, detail)


def main():
    live = sys.argv[1] if len(sys.argv) > 1 else None
    totals = json.loads((ROOT / "site" / "results.json").read_text(encoding="utf-8"))
    real = totals["real"]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 900})
        problems = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto(live or (ROOT / "site" / "index.html").as_uri())
        text = page.inner_text("main")
        check("the answer is said first", page.inner_text(".answer") in ("Honest answer: it cannot tell yet.", "Yes, a little: the model beats luck."), page.inner_text(".answer"))
        check("the page shows the totals of results.json", f"I sent {real['applications']} applications. For {real['rows']} of them" in text and f"{real['rejected']} of those were rejected" in text)
        check("the verdict fits the p value", ("cannot tell" in page.inner_text(".answer")) == (real["chance"]["p_value"] >= 0.05), f"p = {real['chance']['p_value']:.2f}")
        check("two charts, each with a name and a description", page.locator("svg[role=img]").count() == 2 and page.locator("svg desc").count() == 2)
        check("one dot per model", page.locator("svg circle").count() == len(real["models"]) - 1)
        page.locator("summary").click()
        check("the numbers behind the chart can be opened as a table", page.locator("details table tbody tr").count() == len(real["models"]) - 1)
        tip = page.locator("svg g title").first.text_content()
        check("a mark tells its value on hover", "over the repeats" in tip, tip)
        check("the invented-data test is shown with its verdicts", page.locator("section table").last.locator("tbody tr").count() == len(totals["invented"]))
        if not live:
            page.screenshot(path=ROOT / "docs" / "report.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 800})
        check("the page fits a phone", page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        dark = browser.new_page(viewport={"width": 1000, "height": 900}, color_scheme="dark")
        dark.goto(page.url)
        check("dark mode has its own colours", dark.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(11, 11, 11)")
        if not live:
            dark.locator("section").first.screenshot(path=ROOT / "docs" / "models-dark.png")
        check("no script errors", not problems)
        browser.close()
    print(sum(results), "of", len(results))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
