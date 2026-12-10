# Will It Reject Me?

**A scikit-learn classifier on my own job applications, judged honestly. Today's answer: it cannot tell yet.**

Report: **https://lukascs.github.io/will-it-reject-me/**

I apply to many jobs with [a tool I built](https://github.com/LukasCS). It keeps the history: every posting,
when I applied, when a rejection came. This project asks one question of that history: *can a model say in
advance which applications will be rejected within five days?*

On 2026-12-10: 180 applications sent, 115 of them with a closed five-day answer window, 14 rejected inside
it. The best of four models ranks them with an AUC of 0.62. The same procedure on shuffled answers does at
least as well in 24 of 100 tries (p = 0.24). So the honest result is "no pattern shown", and the report says
how many answered applications it would take to show one.

![The report](docs/report.png)

Only totals are published. No company, no posting and no row of the history is in this repository or on the
page; `wirm/publish.py` refuses to write anything else, and a test holds it to that.

## Why a "no" is the interesting part

With 14 rejections it is easy to build a model that looks good and is not. What this project does about it:

- **No leakage through preprocessing.** Each model is a `Pipeline`: TF-IDF word weights, scaling and the
  filling of gaps are learned inside each training fold only.
- **No leakage through companies.** Folds are `StratifiedGroupKFold` by company. A test builds data where a
  company's name gives away the answer: without grouping the word model scores above 0.9, with grouping it
  does not.
- **No "no answer yet" counted as "not rejected".** Applications younger than the answer window are left out.
- **Picking a winner is part of the test.** The best of four models on 115 rows reaches an AUC of 0.56 on
  shuffled answers on average, and 0.69 in 95 of 100 tries, not 0.5. The permutation test repeats the whole
  procedure, the picking included.
- **Probabilities are judged too**, with the Brier skill against always saying the base rate.
- **The method is tested where the truth is known.** On invented histories it finds nothing when nothing is
  planted, and finds a planted pattern at 500 rows but not at 115.
- **How many rows until it could know** is worked out (Hanley and McNeil, 1982): about 126 answered
  applications for a true AUC of 0.70 if the ranking were already known, 498 for 0.60. A model that must
  first learn the ranking needs more.

## The models

| Name | What it sees |
|---|---|
| base rate | nothing: always says the share of rejections in the training fold |
| numbers | fit score, posting age, length of the posting, hour sent, application system, remote or not; logistic regression |
| words | title and text of the posting as TF-IDF of words and word pairs; logistic regression |
| numbers + words | both, in one `ColumnTransformer` |
| small trees | the numbers, in `HistGradientBoostingClassifier` with depth 2 |

## Run it

Python 3.13.

```
pip install -r requirements.txt
python -m pytest -q                      # 6 tests
python -m wirm                           # the whole pipeline on invented data: no private history needed
python -m wirm --db path/to/jobs.db      # on a real history (a JobsAPP database; opened read-only)
python -m wirm --page-only               # writes site/index.html again from site/results.json
```

The real run uses four processor cores and took three minutes on my laptop.

## Files

| File | What it does |
|---|---|
| `wirm/history.py` | reads the history, read-only; closes the answer window; one group per company |
| `wirm/synthetic.py` | invented histories with a pattern of known strength |
| `wirm/model.py` | the pipelines, grouped cross-validation, the permutation test, calibration, rows needed |
| `wirm/publish.py` | what may leave the laptop: numbers and model names, no group under five |
| `wirm/report.py` | the page: two SVG charts, tables, light and dark |
| `site/results.json` | the published totals |

## How it was checked

- `python -m pytest -q`: 6 tests (a planted pattern is found and chance is not; companies never sit on both
  sides of a split; the answer window; the publishing guard; the rows-needed formula; the page).
- `python tools/see_it_run.py`: 11 checks in a real Chrome on the built page, and on the published page when
  given its address.
- An accessibility scan of the page found nothing to report.
- GitHub Actions runs the tests and the whole pipeline on invented data, then builds the page from the
  committed totals. The real history never leaves my laptop.

## Limits

One person's history, eight days of sending, one snapshot. "Rejected within five days" is the only outcome
with enough answers so far; interviews are too few to model. The numbers will move as the history grows; the
date on the page says which snapshot it shows.

## License

MIT, see [LICENSE](LICENSE).
