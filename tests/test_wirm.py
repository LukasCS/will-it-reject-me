import json
import sqlite3
import warnings

import numpy as np
import pytest

from wirm import history, model, publish, report, synthetic

warnings.filterwarnings("ignore", category=FutureWarning)
model.WORKERS = 2


def test_a_planted_pattern_is_found_and_pure_chance_is_not():
    found = model.evaluate(synthetic.make(400, signal=2.0, seed=3), repeats=2, permutations=19)
    assert found["chance"]["observed_auc"] > 0.7
    assert found["chance"]["p_value"] == pytest.approx(1 / 20)  # no shuffle did as well
    assert found["models"][found["best"]]["brier_skill"] > 0.03
    nothing = model.evaluate(synthetic.make(400, signal=0.0, seed=3), repeats=2, permutations=19)
    assert nothing["chance"]["p_value"] > 0.05
    assert all(m["brier_skill"] < 0.02 for m in nothing["models"].values())


def test_a_company_never_sits_on_both_sides_of_a_split():
    # Every company has its own word and all of its postings share one answer. A split that put a company on
    # both sides would let the word model read the answer off the company's word and score close to 1.
    frame = synthetic.make(300, signal=0.0, seed=5)
    frame["group"] = [f"company-{i % 30}" for i in range(len(frame))]  # ten postings per company
    answers = {group: i % 4 == 0 for i, group in enumerate(sorted(frame["group"].unique()))}
    frame["rejected"] = frame["group"].map(answers).astype(int)
    frame["text"] = frame["text"] + " " + (frame["group"].str.replace("-", "") + " ") * 5
    y = frame["rejected"].to_numpy()
    grouped = model.scores(y, model.out_of_fold(model.candidates()["words"], frame, seed=0))["auc"]
    assert grouped < 0.65
    leaky = frame.assign(group=[f"row-{i}" for i in range(len(frame))])  # the same data with the grouping taken away
    assert model.scores(y, model.out_of_fold(model.candidates()["words"], leaky, seed=0))["auc"] > 0.9


def test_only_applications_with_a_closed_window_count(tmp_path):
    path = tmp_path / "jobs.db"
    db = sqlite3.connect(path)
    db.executescript("""
        create table jobs (id, title, company, source, remote, description_text, posted_at, score, fit);
        create table status_log (job_id, at, status);
        create table mail_replies (job_id, received, kind);
        insert into jobs values (1,'A','Acme','ashby',1,'one two three','2026-11-01T00:00:00+00:00',70,55),
                                (2,'B','Acme','ashby',1,'four','2026-11-01T00:00:00+00:00',70,null),
                                (3,'C','Bolt','lever',null,'five','2026-11-01T00:00:00+00:00',70,80),
                                (4,'D','Core','ashby',0,'six','2026-11-01T00:00:00+00:00',70,80);
        insert into status_log values (1,'2026-11-10T10:00:00+00:00','applied'), (2,'2026-11-10T11:00:00+00:00','applied'),
                                      (3,'2026-11-10T12:00:00+00:00','applied'), (4,'2026-11-19T12:00:00+00:00','applied'),
                                      (1,'2026-11-12T10:00:00+00:00','rejected');
        insert into mail_replies values (2,'2026-11-18T09:00:00','rejected'), (3,'2026-11-11T09:00:00','rejected'), (null,'2026-11-11T09:00:00','rejected');
    """)
    db.commit()
    db.close()
    frame, counts = history.load(path)
    assert counts == {"applications": 4, "too_young": 1, "window_days": 5, "late_rejections": 1}
    # 1: rejected after two days. 2: the rejection came after eight days, outside the window. 3: by mail, next day.
    # 4 is the newest application: its window is still open, so it is not a row.
    assert frame["rejected"].tolist() == [1, 0, 1]
    assert frame["group"].tolist() == ["acme", "acme", "bolt"]
    assert frame.loc[0, "description_words"] == 3 and frame.loc[0, "posting_age_days"] == pytest.approx(9 + 10 / 24)
    assert np.isnan(frame.loc[1, "fit"]) and frame.loc[2, "remote"] == "unknown"
    # "Now" is the newest application. With a window of 9.05 days only the first one is old enough.
    old_enough, counts = history.load(path, window_days=9.05)
    assert counts["too_young"] == 3 and len(old_enough) == 1
    assert not model.enough(frame)


def test_nothing_but_totals_can_be_published():
    good = {"made": "2026-12-10", "real": {"rows": 115, "rejected": 14, "companies": 86, "best": "words", "calibration": [{"rows": 29, "said": 0.1, "happened": 0.03}]}}
    assert publish.check(good) is good
    for broken in ({"real": {**good["real"], "best": "Acme Corp"}}, {"real": {**good["real"], "rejected": 3}},
                   {"real": {**good["real"], "calibration": [{"rows": 4, "said": 0.1, "happened": 0.0}]}}, {"words": ["senior"]}, {"Acme Corp!": 1}):
        with pytest.raises(publish.NotPublishable):
            publish.check(broken)


def test_rows_needed_follows_the_strength_of_the_pattern():
    assert model.detectable(200, 0.15, 0.5) == pytest.approx(0.05, abs=0.001)  # no pattern: found in 5 of 100 tries, by definition
    needed = [model.rows_needed(0.12, auc) for auc in (0.6, 0.7, 0.8)]
    assert needed == sorted(needed, reverse=True) and needed[0] > 5 * needed[2]
    assert model.detectable(needed[1], 0.12, 0.7) >= 0.8 > model.detectable(needed[1] // 2, 0.12, 0.7)
    assert model.rows_needed(0.05, 0.7) > model.rows_needed(0.3, 0.7)  # rare rejections need more rows


def test_the_page_is_made_from_the_totals_alone():
    results = json.loads(json.dumps({
        "made": "2026-12-10",
        "invented": [{"rows": 100, "signal": 0.0, "chance": {"observed_auc": 0.51, "p_value": 0.6}}, {"rows": 500, "signal": 1.5, "chance": {"observed_auc": 0.72, "p_value": 0.02}}],
        "needed": [{"auc": 0.6, "rows": 498, "chance_today": 0.3}, {"auc": 0.8, "rows": 53, "chance_today": 0.98}],
    }))
    without = report.page(results)
    assert "built without the real history" in without and "<td>found</td>" in without and "<td>not found</td>" in without
    interval = {"mean": 0.6, "low": 0.55, "high": 0.66}
    results["real"] = {"applications": 180, "too_young": 65, "window_days": 5, "rows": 115, "rejected": 14, "companies": 86, "base_rate": 0.12, "repeats": 20, "folds": 5, "best": "words",
                       "models": {name: {"auc": interval, "average_precision": interval, "brier": interval, "brier_skill": 0.01} for name in ("base rate", "numbers", "words")},
                       "chance": {"permutations": 200, "observed_auc": 0.6, "p_value": 0.24, "shuffled_auc": {"mean": 0.55, "p95": 0.69}}, "calibration": [{"rows": 58, "said": 0.11, "happened": 0.05}]}
    page = report.page(results)
    assert "it cannot tell yet" in page and "24 of 100 tries" in page and page.count("<svg") == 2
    results["real"]["chance"]["p_value"] = 0.01
    assert "the model beats luck" in report.page(results)
