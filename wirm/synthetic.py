"""Makes an invented application history with the same columns as the real one.

It exists for two reasons: anybody can run the whole pipeline without private data, and the tests can plant
a signal of known strength and check that the pipeline finds it when it is there and finds nothing when it
is not.
"""
import numpy as np
import pandas as pd

from .history import COLUMNS

FILLER = ("team product customers build work experience role company skills engineering support data systems "
          "communication remote growth mission benefits tools process quality design learn collaborate").split()
SENIOR = "senior staff lead principal years-of-experience ownership architecture mentor".split()
JUNIOR = "junior graduate entry intern trainee learning-budget onboarding early-career".split()


def make(n=600, signal=1.5, base_rate=0.15, seed=0):
    """`signal` is how strongly seniority words and a low fit score push towards rejection. 0 means pure chance."""
    rng = np.random.default_rng(seed)
    companies = [f"company-{i}" for i in range(max(8, int(n * 0.7)))]
    rows = []
    for _ in range(n):
        seniority = rng.normal()  # the hidden cause
        fit = float(np.clip(60 - 12 * seniority + rng.normal(0, 12), 0, 100))
        words = list(rng.choice(FILLER, size=rng.integers(60, 160)))
        words += list(rng.choice(SENIOR if seniority > 0 else JUNIOR, size=int(abs(seniority) * 4)))
        rng.shuffle(words)
        logit = np.log(base_rate / (1 - base_rate)) + signal * seniority
        rows.append({
            "text": " ".join(words),
            "fit": fit if rng.random() > 0.05 else None,  # some gaps, as in real data
            "score": float(rng.normal(70, 10)),
            "description_words": len(words),
            "posting_age_days": float(rng.exponential(6)),
            "sent_hour": int(rng.integers(0, 24)),
            "ats": str(rng.choice(["ashby", "greenhouse", "lever"], p=[0.55, 0.4, 0.05])),
            "remote": str(rng.choice(["1", "0", "unknown"], p=[0.5, 0.3, 0.2])),
            "group": str(rng.choice(companies)),
            "rejected": int(rng.random() < 1 / (1 + np.exp(-logit))),
        })
    return pd.DataFrame(rows, columns=COLUMNS)
