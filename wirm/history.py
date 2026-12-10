"""Reads the application history out of a JobsAPP database. Read-only; the rows never leave the laptop.

One row per application whose answer window has closed: it was sent at least WINDOW_DAYS before the newest
application in the database. The label says whether a rejection arrived inside that window. Applications
that are too young are counted and left out: "no rejection yet" after one day is not an answer.
"""
import sqlite3
from datetime import datetime

import pandas as pd

WINDOW_DAYS = 5
NUMBERS = ["fit", "score", "description_words", "posting_age_days", "sent_hour"]
KINDS = ["ats", "remote"]
COLUMNS = ["text", *NUMBERS, *KINDS, "group", "rejected"]


def _time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None) if text else None


def load(db_path, window_days=WINDOW_DAYS):
    """Returns (rows, counts). `rows` has the columns of COLUMNS; `counts` are totals about what was left out."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        sent = {job: _time(at) for job, at in db.execute("select job_id, min(at) from status_log where status='applied' group by 1")}
        answered = {}
        for query in ("select job_id, min(at) from status_log where status='rejected' group by 1",
                      "select job_id, min(received) from mail_replies where kind='rejected' and job_id is not null group by 1"):
            for job, at in db.execute(query):
                when = _time(at)
                if when and (job not in answered or when < answered[job]):
                    answered[job] = when
        jobs = {row[0]: row for row in db.execute(
            "select id, title, company, source, remote, description_text, posted_at, score, fit from jobs where id in (select job_id from status_log where status='applied')")}
    finally:
        db.close()

    newest = max(sent.values())
    rows, too_young = [], 0
    for job, at in sent.items():
        if job not in jobs:
            continue
        if (newest - at).total_seconds() < window_days * 86400:
            too_young += 1
            continue
        _, title, company, source, remote, text, posted, score, fit = jobs[job]
        answer = answered.get(job)
        posted_at = _time(posted)
        rows.append({
            "text": f"{title or ''}. {text or ''}",
            "fit": fit,
            "score": score,
            "description_words": len((text or "").split()),
            "posting_age_days": (at - posted_at).total_seconds() / 86400 if posted_at else None,
            "sent_hour": at.hour,
            "ats": source or "unknown",
            "remote": "unknown" if remote is None else str(remote),
            "group": (company or f"job-{job}").strip().lower(),  # one company never sits on both sides of a split
            "rejected": int(answer is not None and (answer - at).total_seconds() <= window_days * 86400),
        })
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in NUMBERS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    counts = {"applications": len(sent), "too_young": too_young, "window_days": window_days,
              "late_rejections": sum(1 for job, when in answered.items() if job in sent and (when - sent[job]).total_seconds() > window_days * 86400)}
    return frame, counts
