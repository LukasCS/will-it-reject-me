"""The models and the way they are judged.

Every model is a scikit-learn Pipeline, so everything that learns from data (word weights, scaling, filling
of gaps) is fitted inside each training fold only. Folds are stratified and grouped by company: postings of
one company never sit on both sides of a split.
"""
import math

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .history import KINDS, NUMBERS

FOLDS = 5
WORKERS = 4  # processor cores this may use; the laptop has other work
BASELINE = "base rate"


def candidates():
    numbers = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    kinds = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    words = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=4000)
    table = [("numbers", numbers, NUMBERS), ("kinds", kinds, KINDS)]
    logistic = lambda c: LogisticRegression(alpha=1 / c, max_iter=2000)  # alpha is 1/C since scikit-learn 1.10
    return {
        BASELINE: Pipeline([("model", DummyClassifier(strategy="prior"))]),
        "numbers": Pipeline([("columns", ColumnTransformer(table)), ("model", logistic(0.3))]),
        "words": Pipeline([("columns", ColumnTransformer([("words", words, "text")])), ("model", logistic(1.0))]),
        "numbers + words": Pipeline([("columns", ColumnTransformer([*table, ("words", words, "text")])), ("model", logistic(0.5))]),
        "small trees": Pipeline([("columns", ColumnTransformer([("numbers", SimpleImputer(strategy="median"), NUMBERS), ("kinds", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KINDS)])),
                                 ("model", HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.05, random_state=0))]),
    }


def out_of_fold(model, frame, seed, labels=None):
    """One pass of cross-validation: for every row, the probability from a model that never saw that row."""
    y = frame["rejected"].to_numpy() if labels is None else labels
    predicted = np.zeros(len(frame))
    for train, test in StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(frame, y, frame["group"]):
        fitted = clone(model).fit(frame.iloc[train], y[train])
        predicted[test] = fitted.predict_proba(frame.iloc[test])[:, 1]
    return predicted


def scores(y, predicted):
    return {"auc": float(roc_auc_score(y, predicted)), "average_precision": float(average_precision_score(y, predicted)), "brier": float(brier_score_loss(y, predicted))}


def enough(frame):
    """Can this history be cross-validated at all? Every fold needs rejections from several companies."""
    rejected = frame[frame["rejected"] == 1]
    return len(frame) >= 40 and rejected["group"].nunique() >= FOLDS and frame[frame["rejected"] == 0]["group"].nunique() >= FOLDS


def evaluate(frame, repeats=20, permutations=200, seed=0):
    """Judges every candidate. Returns totals only: no row, no word, no company."""
    y = frame["rejected"].to_numpy()
    models = candidates()
    work = Parallel(n_jobs=WORKERS)
    kept = {name: work(delayed(out_of_fold)(model, frame, seed + r) for r in range(repeats)) for name, model in models.items()}
    runs = {name: [scores(y, predicted) for predicted in kept[name]] for name in models}
    summary = {}
    for name, results in runs.items():
        summary[name] = {metric: {"mean": float(np.mean([r[metric] for r in results])), "low": float(np.percentile([r[metric] for r in results], 2.5)), "high": float(np.percentile([r[metric] for r in results], 97.5))}
                         for metric in ("auc", "average_precision", "brier")}
        # Brier skill: 0 = as good as always saying the base rate, 1 = perfect, below 0 = worse than the base rate.
        summary[name]["brier_skill"] = 1 - summary[name]["brier"]["mean"] / summary[BASELINE]["brier"]["mean"]
    best = max((name for name in models if name != BASELINE), key=lambda name: summary[name]["auc"]["mean"])

    # Is the best model better than luck? The same procedure on shuffled labels, many times. Picking the best
    # of four models is part of the procedure, so it is repeated on every shuffle too.
    rng = np.random.default_rng(seed)
    observed = summary[best]["auc"]["mean"]
    def one_shuffle(p, shuffled):
        return max(roc_auc_score(shuffled, out_of_fold(model, frame, seed + p, shuffled)) for name, model in models.items() if name != BASELINE)
    by_chance = work(delayed(one_shuffle)(p, rng.permutation(y)) for p in range(permutations))
    p_value = (1 + sum(value >= observed for value in by_chance)) / (permutations + 1)

    predicted = np.mean(kept[best], axis=0)
    return {
        "rows": int(len(frame)), "rejected": int(y.sum()), "companies": int(frame["group"].nunique()),
        "base_rate": float(y.mean()), "repeats": repeats, "folds": FOLDS,
        "models": summary, "best": best,
        "chance": {"permutations": permutations, "observed_auc": observed, "p_value": float(p_value),
                   "shuffled_auc": {"mean": float(np.mean(by_chance)), "p95": float(np.percentile(by_chance, 95))} if by_chance else None},
        "calibration": calibration(y, predicted),
    }


def calibration(y, predicted, bins=4, smallest=10):
    """Said versus happened, in equal-sized groups. A group under `smallest` rows is merged away, not shown."""
    order = np.argsort(predicted)
    bins = max(1, min(bins, len(y) // smallest))
    return [{"rows": int(len(part)), "said": float(predicted[part].mean()), "happened": float(y[part].mean())} for part in np.array_split(order, bins)]


def detectable(n, base_rate, auc, alpha=0.05):
    """Chance that a true ranking quality of `auc` shows up as better than luck with n rows (Hanley and McNeil, 1982)."""
    positives, negatives = n * base_rate, n * (1 - base_rate)
    if positives < 2 or negatives < 2:
        return 0.0
    def spread(a):
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        return math.sqrt((a * (1 - a) + (positives - 1) * (q1 - a * a) + (negatives - 1) * (q2 - a * a)) / (positives * negatives))
    z = (auc - 0.5 - 1.645 * spread(0.5)) / spread(auc) if alpha == 0.05 else float("nan")
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def rows_needed(base_rate, auc, power=0.8):
    """How many answered applications until a true `auc` would be found with the given chance."""
    n = 20
    while detectable(n, base_rate, auc) < power and n < 200_000:
        n = math.ceil(n * 1.05)
    return n
