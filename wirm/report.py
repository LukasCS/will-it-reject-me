"""Turns the totals into one page: site/index.html. No script library; the charts are SVG written here."""
from html import escape

from .model import BASELINE

CSS = """
:root { --plane:#f9f9f9; --surface:#ffffff; --ink:#191919; --soft:#666666; --grid:#e3e3e3; --series:#257de0; --link:#1757ac; --band:#efefef; --mark:#191919; }
@media (prefers-color-scheme: dark) { :root { --plane:#0b0b0b; --surface:#191919; --ink:#efefef; --soft:#9c9c9c; --grid:#333333; --series:#338ced; --link:#84b9f3; --band:#383838; --mark:#efefef; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--plane); color:var(--ink); font:17px/1.55 system-ui,"Segoe UI",sans-serif; }
main { max-width:860px; margin:0 auto; padding:40px 20px 60px; }
h1 { font-size:clamp(2rem,6vw,3rem); line-height:1.1; margin:0 0 6px; }
h2 { font-size:1.35rem; margin:0 0 8px; }
p { margin:0 0 12px; } a { color:var(--link); }
.soft { color:var(--soft); font-size:.93rem; }
.answer { font-size:clamp(1.5rem,4.5vw,2.1rem); font-weight:700; margin:18px 0 8px; }
section { background:var(--surface); border:1px solid var(--grid); border-radius:14px; padding:22px; margin:26px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:18px 0 0; padding:0; list-style:none; }
.tiles li { background:var(--surface); border:1px solid var(--grid); border-radius:12px; padding:14px 16px; }
.tiles b { display:block; font-size:1.9rem; line-height:1.1; }
svg { display:block; width:100%; height:auto; min-width:520px; }
svg text { fill:var(--soft); font:13px system-ui,"Segoe UI",sans-serif; }
svg text.name, svg text.value { fill:var(--ink); }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:.95rem; margin-top:10px; }
th,td { text-align:right; padding:6px 10px; border-bottom:1px solid var(--grid); }
th:first-child, td:first-child { text-align:left; }
details { margin-top:10px; } summary { cursor:pointer; color:var(--link); min-height:28px; }
:focus-visible { outline:3px solid var(--series); outline-offset:2px; }
"""


def _interval_chart(real):
    """Ranking quality of each model: a dot for the mean, a bar for the spread over the repeats, luck as a band behind."""
    names = [name for name in real["models"] if name != BASELINE]
    low, high, left, width, row = 0.3, 0.9, 150, 540, 44
    x = lambda value: left + (min(max(value, low), high) - low) / (high - low) * width
    height = 46 + row * len(names) + 34
    chance = real["chance"]["shuffled_auc"]
    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="c1t c1d"><title id="c1t">Ranking quality (AUC) of four models</title>'
             f'<desc id="c1d">Every model lies inside the range that shuffled answers reach. The table below holds the numbers.</desc>']
    parts.append(f'<rect x="{x(low):.1f}" y="30" width="{x(chance["p95"]) - x(low):.1f}" height="{row * len(names) + 8}" fill="var(--band)" rx="4"><title>Shuffled answers reach up to {chance["p95"]:.2f} in 95 of 100 tries</title></rect>')
    parts.append(f'<text x="{x(low) + 8:.1f}" y="22">what shuffled answers reach (95 of 100 tries)</text>')
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        parts.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="30" y2="{height - 30}" stroke="var(--grid)"/><text x="{x(tick):.1f}" y="{height - 12}" text-anchor="middle">{tick:.1f}</text>')
    for index, name in enumerate(names):
        auc, y = real["models"][name]["auc"], 56 + row * index
        parts.append(f'<text class="name" x="{left - 14}" y="{y + 5}" text-anchor="end">{escape(name)}</text>'
                     f'<g><title>{escape(name)}: {auc["mean"]:.2f} (from {auc["low"]:.2f} to {auc["high"]:.2f} over the repeats)</title>'
                     f'<line x1="{x(auc["low"]):.1f}" x2="{x(auc["high"]):.1f}" y1="{y}" y2="{y}" stroke="var(--series)" stroke-width="4" stroke-linecap="round"/>'
                     f'<circle cx="{x(auc["mean"]):.1f}" cy="{y}" r="7" fill="var(--series)" stroke="var(--surface)" stroke-width="2"/>'
                     f'<rect x="{left}" y="{y - 20}" width="{width}" height="40" fill="transparent"/></g>'
                     f'<text class="value" x="{x(auc["high"]) + 12:.1f}" y="{y + 5}">{auc["mean"]:.2f}</text>')
    parts.append(f'<text x="{left + width + 20}" y="{height - 12}">AUC</text></svg>')
    return f'<div class="scroll" tabindex="0" role="region" aria-label="Chart: ranking quality of four models">{"".join(parts)}</div>'


def _needed_chart(results):
    """How many answered applications until a true ranking quality would be found."""
    needed, today = results["needed"], results.get("real", {}).get("rows")
    top, left, width, row = max(item["rows"] for item in needed), 150, 520, 38
    x = lambda rows: left + rows / top * width
    height = 30 + row * len(needed) + 20
    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="c2t c2d"><title id="c2t">Answered applications needed</title><desc id="c2d">A weak pattern needs several hundred answered applications; a strong one under a hundred.</desc>']
    for index, item in enumerate(needed):
        y = 30 + row * index
        parts.append(f'<text class="name" x="{left - 14}" y="{y + 17}" text-anchor="end">true AUC {item["auc"]:.2f}</text>'
                     f'<g><title>A true AUC of {item["auc"]:.2f} needs about {item["rows"]} answered applications</title><rect x="{left}" y="{y}" width="{max(x(item["rows"]) - left, 4):.1f}" height="24" rx="4" fill="var(--series)"/></g>'
                     f'<text class="value" x="{x(item["rows"]) + 10:.1f}" y="{y + 17}">{item["rows"]}</text>')
    if today:
        parts.append(f'<line x1="{x(today):.1f}" x2="{x(today):.1f}" y1="14" y2="{height - 14}" stroke="var(--mark)" stroke-width="2" stroke-dasharray="4 4"/><text class="name" x="{x(today) + 6:.1f}" y="{height - 4}">today: {today}</text>')
    parts.append("</svg>")
    return f'<div class="scroll" tabindex="0" role="region" aria-label="Chart: answered applications needed">{"".join(parts)}</div>'


def _table(head, rows):
    cells = lambda tag, row: "".join(f"<{tag}{' scope=col' if tag == 'th' else ''}>{cell}</{tag}>" for cell in row)
    return f'<div class="scroll" tabindex="0" role="region" aria-label="Table: {escape(head[0])}"><table><thead><tr>{cells("th", head)}</tr></thead><tbody>{"".join(f"<tr>{cells('td', row)}</tr>" for row in rows)}</tbody></table></div>'


def page(results):
    real = results.get("real")
    body = ['<p class="soft">scikit-learn on my own job applications</p><h1>Will It Reject Me?</h1>']
    if real:
        found = real["chance"]["p_value"] < 0.05
        best = real["models"][real["best"]]
        body.append(f'<p class="answer">{"Yes, a little: the model beats luck." if found else "Honest answer: it cannot tell yet."}</p>')
        body.append(f'<p>I sent {real["applications"]} applications. For {real["rows"]} of them the {real["window_days"]}-day answer window has closed, and {real["rejected"]} of those were rejected inside it. '
                    f'Four models tried to say in advance which ones. The best ranks them with an AUC of {best["auc"]["mean"]:.2f}, where 0.5 is a coin and 1.0 is perfect. '
                    f'The same procedure on shuffled answers does at least as well in {round(real["chance"]["p_value"] * 100)} of 100 tries.</p>')
        body.append(f'<ul class="tiles"><li><b>{real["applications"]}</b>applications sent</li><li><b>{real["rows"]}</b>with a closed answer window</li><li><b>{real["rejected"]}</b>rejected inside it</li><li><b>{real["chance"]["p_value"]:.2f}</b>chance that this is luck (p)</li></ul>')
        body.append(f'<p class="soft" style="margin-top:14px">Numbers of {escape(results["made"])}. This page holds totals only: no company, no posting, no row of the history is published.</p>')
        rows = [[escape(name), f'{m["auc"]["mean"]:.2f}', f'{m["auc"]["low"]:.2f} to {m["auc"]["high"]:.2f}', f'{m["average_precision"]["mean"]:.2f}', f'{m["brier_skill"]:+.2f}'] for name, m in real["models"].items() if name != BASELINE]
        body.append(f'<section><h2>Every model is inside what luck reaches</h2><p>Dot: mean over {real["repeats"]} repeats of {real["folds"]}-fold cross-validation. Bar: the spread over the repeats. '
                    f'The grey band does not end at 0.5: when the best of four models is picked on {real["rows"]} rows, shuffled answers reach {real["chance"]["shuffled_auc"]["mean"]:.2f} on average and {real["chance"]["shuffled_auc"]["p95"]:.2f} in 95 of 100 tries. Picking a winner flatters it, so the test repeats the picking.</p>'
                    f'{_interval_chart(real)}<details><summary>The numbers as a table</summary>{_table(["Model", "AUC", "Spread", "Average precision", "Brier skill"], rows)}'
                    f'<p class="soft">Average precision of always saying the base rate: {real["base_rate"]:.2f}. Brier skill: 0 is as good as always saying the base rate, below 0 is worse.</p></details></section>')
        calibration = [[f'{group["rows"]}', f'{group["said"] * 100:.0f} %', f'{group["happened"] * 100:.0f} %'] for group in real["calibration"]]
        body.append(f'<section><h2>What it said, what happened</h2><p>The rows in four groups, from the lowest predicted risk to the highest, each prediction made by a model that never saw that row. The model "{escape(real["best"])}" barely moves away from the base rate of {real["base_rate"] * 100:.0f} %: it has learned that it knows little.</p>{_table(["Rows in the group", "Model said", "Rejected"], calibration)}</section>')
    else:
        body.append('<p class="answer">This copy was built without the real history.</p><p>Below: the same pipeline on invented data.</p>')

    body.append(f'<section><h2>How many applications until it could know</h2><p>If postings really differ in how likely they reject me, how many answered applications are needed to see it with a chance of 80 %? '
                f'The bars hold for a ranking that is already known (Hanley and McNeil, 1982). A model that must first learn the ranking needs more.</p>{_needed_chart(results)}</section>')
    invented = [[f'{item["rows"]}', "nothing to find" if item["signal"] == 0 else "a planted pattern", f'{item["chance"]["observed_auc"]:.2f}', f'{item["chance"]["p_value"]:.2f}', "found" if item["chance"]["p_value"] < 0.05 else "not found"] for item in results["invented"]]
    body.append(f'<section><h2>Does the method work at all? A test on invented data</h2><p>The same code on invented histories where the truth is known. With nothing to find it must find nothing. With a planted pattern it should find it, once there are enough rows.</p>'
                f'{_table(["Rows", "Truth", "Best AUC", "p", "Verdict"], invented)}</section>')
    body.append('<section><h2>How it is done</h2><p>Each model is a scikit-learn pipeline: word weights (TF-IDF), scaling and the filling of gaps are learned inside each training fold only. Folds are stratified and grouped by company, so postings of one company never sit on both sides. '
                'Applications younger than the answer window are left out, because "no rejection yet" after one day is not an answer. The verdict comes from a permutation test that repeats the whole procedure, the picking of the best model included.</p>'
                '<p><a style="display:inline-block;padding:4px 0" href="https://github.com/LukasCS/will-it-reject-me">The code, and how to run it on your own history</a></p></section>')
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Will It Reject Me?</title><meta name="description" content="A classifier on my own job applications, judged honestly, with the number of applications it would need to know more."><style>{CSS}</style></head><body><main>{"".join(body)}</main></body></html>\n'
