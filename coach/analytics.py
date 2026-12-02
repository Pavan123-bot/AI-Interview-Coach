"""Aggregations over the SQLite history for the dashboard and analytics pages.  Every number comes from stored answers/sessions."""
from __future__ import annotations
import json
import pandas as pd
from . import tracker
from .config import DIFFICULTY_LEVELS


def answers_frame(path=None) -> pd.DataFrame:
    a = tracker.answers(path)
    if a.empty:
        return a
    a["when"] = pd.to_datetime(a["ts"], unit="s")
    comps = a["components"].apply(lambda s: json.loads(s) if s else {})
    a["grounding"] = comps.apply(lambda c: c.get("evidence"))
    a["difficulty_idx"] = a["difficulty"].map({n: i for i, n in enumerate(DIFFICULTY_LEVELS)})
    a["n"] = range(1, len(a) + 1)
    return a


def overview(path=None) -> dict | None:
    """Headline numbers; None when nothing has been answered yet."""
    a = answers_frame(path)
    if a.empty:
        return None
    s = tracker.sessions(path)
    return dict(n_sessions=int(len(s)), n_answers=int(len(a)), avg_score=float(a["score"].mean()), avg_grounding=float(a["grounding"].dropna().mean()) if a["grounding"].notna().any() else None,
                last_difficulty=str(a.iloc[-1]["difficulty"]), last_readiness=(float(s["readiness"].dropna().iloc[-1]) if s["readiness"].notna().any() else None),
                flagged_answers=int((a["flagged"] > 0).sum()))


def recent_activity(n: int = 8, path=None) -> pd.DataFrame:
    a = answers_frame(path)
    if a.empty:
        return a
    out = a.tail(n).iloc[::-1]
    return pd.DataFrame(dict(Date=out["when"].dt.strftime("%d %b %Y %H:%M"), Question=out["question"].fillna(out["qid"]), Category=out["qtype"].str.title(),
                             Difficulty=out["difficulty"], Score=(out["score"]).round(1)))


def category_performance(path=None) -> pd.DataFrame:
    a = answers_frame(path)
    if a.empty:
        return a
    return a.groupby("qtype").agg(avg_score=("score", "mean"), questions=("score", "size")).reset_index().rename(columns={"qtype": "category"})


def difficulty_progression(path=None) -> pd.DataFrame:
    a = answers_frame(path)
    return a[["n", "difficulty", "difficulty_idx", "score", "session_id"]] if len(a) else a


def claims_by_session(path=None) -> pd.DataFrame:
    """Supported / partially supported / unsupported claim counts per session (only answers saved with details)."""
    a = tracker.answers(path)
    rows = []
    for _, r in a.iterrows():
        if r.get("evaluation"):
            c = json.loads(r["evaluation"])["claims"]
            rows.append(dict(session_id=r["session_id"], supported=c["n_supported"], partial=c["n_partial"], unsupported=c["n_unsupported"]))
    return pd.DataFrame(rows).groupby("session_id").sum().reset_index() if rows else pd.DataFrame(columns=["session_id", "supported", "partial", "unsupported"])


def answer_choices(path=None) -> pd.DataFrame:
    """Answers that have stored details (selectable on the Answer Evaluation page), newest first."""
    a = tracker.answers(path)
    if a.empty:
        return a
    a = a[a["evaluation"].notna()].copy()
    a["when"] = pd.to_datetime(a["ts"], unit="s")
    return a.iloc[::-1]
