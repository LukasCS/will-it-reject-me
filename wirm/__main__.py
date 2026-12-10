"""python -m wirm --db <path to a JobsAPP database>     judge the models on the real history
python -m wirm                                       the same pipeline on invented data only

Writes site/results.json (totals only) and site/index.html.
"""
import argparse
import datetime
import json
import pathlib
import warnings

from . import history, model, publish, report, synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db")
    parser.add_argument("--out", default="site")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--page-only", action="store_true", help="write index.html again from the results.json that is there")
    parser.add_argument("--keep-real", action="store_true", help="without --db: keep the real totals already in results.json")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    out = pathlib.Path(args.out)
    out.mkdir(exist_ok=True)
    target = out / "results.json"
    if args.page_only:
        (out / "index.html").write_text(report.page(publish.check(json.loads(target.read_text(encoding="utf-8")))), encoding="utf-8")
        return
    results = {"made": datetime.date.today().isoformat()}

    if args.db:
        frame, counts = history.load(args.db)
        if not model.enough(frame):
            raise SystemExit(f"Not enough answered applications to judge anything: {len(frame)} rows, {int(frame['rejected'].sum())} rejected.")
        results["real"] = {**counts, **model.evaluate(frame, args.repeats, args.permutations)}
        print(f"real history: {len(frame)} rows judged", flush=True)
    elif args.keep_real and target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        if "real" in old:
            results["real"], results["made"] = old["real"], old["made"]

    rows = results.get("real", {}).get("rows", 115)
    rate = results.get("real", {}).get("base_rate", 0.12)
    # The same pipeline on invented histories: nothing to find, and something to find, at today's size and at a larger one.
    results["invented"] = [
        {"rows_asked": n, "signal": signal, **{key: value for key, value in model.evaluate(synthetic.make(n, signal, rate, seed=7), max(4, args.repeats // 4), max(20, args.permutations // 4)).items() if key != "calibration"}}
        for n in (rows, 500) for signal in (0.0, 1.5)
    ]
    results["needed"] = [{"auc": auc, "rows": model.rows_needed(rate, auc), "chance_today": model.detectable(rows, rate, auc)} for auc in (0.6, 0.65, 0.7, 0.75, 0.8)]
    publish.check(results)
    target.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    (out / "index.html").write_text(report.page(results), encoding="utf-8")
    print(f"wrote {target} and {out / 'index.html'}")


if __name__ == "__main__":
    main()
