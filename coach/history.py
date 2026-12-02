"""Read-only views over the persisted interview history (sessions, responses, evidence, claims, mastery events).

Nothing here writes to the database or invents values: every number is an aggregate of stored records.
"""
from __future__ import annotations
import json
import math
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from . import tracker
from .config import DIFFICULTY_LEVELS
from .mastery import level_of
from .synth import disp

DIMS = [("s_technical", "Technical"), ("s_relevance", "Relevance"), ("s_completeness", "Completeness"), ("s_communication", "Communication"),
        ("s_resume_alignment", "Resume Alignment"), ("s_evidence_grounding", "Evidence Grounding")]
WEAK_BELOW = 60      # display rule for "repeated weakness" (scores are 0-100); the real averages are always shown next to it
MIN_ANSWERS, MIN_SESSIONS = 3, 2


def _j(x, default=None):
    try:
        return json.loads(x) if isinstance(x, str) and x else default
    except ValueError:
        return default


# ------------------------------------------------------------------ sessions
def session_list(path=None) -> pd.DataFrame:
    """Sessions that have at least one saved answer, newest first."""
    s = tracker.sessions(path)
    if s.empty:
        return s
    s = s[s["n_answers"] > 0].copy()
    s["date"] = s["started"].dt.strftime("%d %b %Y")
    s["start_time"] = s["started"].dt.strftime("%H:%M")
    s["end_time"] = pd.to_datetime(s["ended"], unit="s").dt.strftime("%H:%M")
    s["skills"] = s["skills_practiced"].map(lambda x: [disp(t) for t in _j(x, [])])
    return s.iloc[::-1].reset_index(drop=True)


def session_label(row) -> str:
    return f"{row['date']} {row['start_time']} · {row['role'] or 'Interview'} · {row['mode'] or ''} · {int(row['questions_completed'] or 0)} Q · avg {row['avg_score']:.0f}"


def responses(session_id: int, path=None) -> pd.DataFrame:
    return tracker.answers(path, session_id=session_id)


def response(answer_id: int, path=None) -> dict | None:
    """One saved response assembled from the persisted columns and the evidence / claims tables."""
    with tracker._conn(path) as c:
        row = c.execute("SELECT * FROM answers WHERE id=?", (answer_id,)).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in c.execute("SELECT * FROM answers LIMIT 0").description]
        r = dict(zip(cols, row))
        ev = [dict(zip(("rank", "section", "page", "text", "retrieval_score", "rerank_score"), e)) for e in
              c.execute("SELECT rank,section,page,text,retrieval_score,rerank_score FROM evidence WHERE response_id=? ORDER BY rank", (answer_id,))]
        cl = [dict(zip(("sentence", "label", "explanation", "personal"), e)) for e in
              c.execute("SELECT claim,status,explanation,personal FROM claims WHERE response_id=? ORDER BY id", (answer_id,))]
    for k in ("strengths", "weaknesses", "missing_concepts", "suggestions"):
        r[k] = _j(r.get(k), [])
    for x in cl:
        x["verdict"], x["personal"], x["parts"] = x["label"], bool(x["personal"]), []
    r["evidence"], r["claims"] = ev, cl
    return r


def difficulty_path(session_id: int, path=None) -> list[str]:
    a = responses(session_id, path)
    return [(lv if isinstance(lv, str) and lv else d) for lv, d in zip(a["level_after"], a["difficulty"])] if len(a) else []


# ------------------------------------------------------------------ comparison
def _session_means(session_id: int, path=None) -> tuple[dict, dict, dict]:
    a = responses(session_id, path)
    cols = [("score", "Overall Score")] + DIMS
    means, sds, ns = {}, {}, {}
    for col, label in cols:
        v = pd.to_numeric(a[col], errors="coerce").dropna() if col in a else pd.Series(dtype=float)
        means[label] = float(v.mean()) if len(v) else None
        sds[label] = float(v.std(ddof=1)) if len(v) > 1 else None
        ns[label] = int(len(v))
    return means, sds, ns


def _status(prev: float, cur: float, sd_p, sd_c, n_p, n_c) -> str:
    """Improved / unchanged / decreased.  'No major change' means the difference is within the statistical noise of the answers
    (one standard error of the difference); with too few answers to estimate noise it falls back to 'the displayed values are equal'."""
    d = cur - prev
    if sd_p is not None and sd_c is not None and n_p > 1 and n_c > 1:
        se = math.sqrt(sd_p ** 2 / n_p + sd_c ** 2 / n_c)
        if abs(d) <= se:
            return "same"
    elif round(prev) == round(cur):
        return "same"
    return "up" if d > 0 else "down"


def compare_sessions(prev_id: int, cur_id: int, path=None) -> list[dict]:
    mp, sp, np_ = _session_means(prev_id, path)
    mc, sc, nc = _session_means(cur_id, path)
    out = []
    for label in mp:
        if mp[label] is None or mc[label] is None:
            out.append(dict(metric=label, previous=mp[label], current=mc[label], change=None, status="n/a"))
            continue
        out.append(dict(metric=label, previous=mp[label], current=mc[label], change=mc[label] - mp[label],
                        status=_status(mp[label], mc[label], sp[label], sc[label], np_[label], nc[label])))
    return out


def skill_compare(prev_id: int, cur_id: int, path=None) -> dict:
    """Mastery (0-100 %) after the previous session vs after the current one for every tracked skill, from the stored mastery events
    (cumulative through each session).  A skill never assessed by that point has no value (None) rather than an invented default."""
    ev = tracker.mastery_events(path)
    tracked = tracker.load_mastery_tracker(path).table()["skill"].tolist()
    rows = []
    for skill in tracked:
        e = ev[ev["skill"] == skill] if len(ev) else ev
        def state(upto):
            x = e[e["session_id"] <= upto] if len(e) else e
            return float(x["after"].iloc[-1]) * 100 if len(x) else None
        p, c = state(prev_id), state(cur_id)
        rows.append(dict(skill=skill, previous=p, current=c, change=None if p is None or c is None else c - p,
                         practiced_in_current=bool(len(e) and (e["session_id"] == cur_id).any()), level=level_of(c / 100, True) if c is not None else "Not assessed"))
    ch = [r for r in rows if r["change"] is not None]
    best = max(ch, key=lambda r: r["change"]) if ch else None
    worst = min(ch, key=lambda r: r["change"]) if ch else None
    return dict(rows=rows, best=best if best and best["change"] > 0 else None, worst=worst if worst and worst["change"] < 0 else None,
                needs_practice=[r for r in rows if r["level"] in ("Beginner", "Developing")])


def compare_meta(prev_id: int, cur_id: int, path=None) -> list[dict]:
    """Readiness, final difficulty and questions completed for two sessions."""
    s = tracker.sessions(path).set_index("id")
    p, c = s.loc[prev_id], s.loc[cur_id]
    out = []
    for label, key in (("Readiness", "readiness"), ("Questions completed", "questions_completed")):
        a, b = p[key], c[key]
        if pd.isna(a) or pd.isna(b):
            out.append(dict(metric=label, previous=None if pd.isna(a) else float(a), current=None if pd.isna(b) else float(b), change=None, status="n/a"))
        else:
            out.append(dict(metric=label, previous=float(a), current=float(b), change=float(b - a), status="same" if round(a) == round(b) else "up" if b > a else "down"))
    da, db = p["final_difficulty"], c["final_difficulty"]
    if da in DIFFICULTY_LEVELS and db in DIFFICULTY_LEVELS:
        d = DIFFICULTY_LEVELS.index(db) - DIFFICULTY_LEVELS.index(da)
        out.append(dict(metric="Final difficulty", previous=da, current=db, change=d, status="same" if d == 0 else "up" if d > 0 else "down"))
    else:
        out.append(dict(metric="Final difficulty", previous=da, current=db, change=None, status="n/a"))
    return out


# ------------------------------------------------------------------ trend
def trend(path=None) -> pd.DataFrame:
    """One row per saved session: average of the overall score and the dimension scores of its answers."""
    a = tracker.answers(path)
    if a.empty:
        return pd.DataFrame()
    s = tracker.sessions(path).set_index("id")
    g = a.groupby("session_id").agg(overall=("score", "mean"), **{lab: (col, "mean") for col, lab in DIMS}, n=("score", "size")).reset_index()
    g["started"] = g["session_id"].map(s["started"])
    g["Readiness"] = g["session_id"].map(s["readiness"])
    g["label"] = g["started"].dt.strftime("%d %b %H:%M") + " (#" + g["session_id"].astype(str) + ")"
    return g.sort_values("session_id").reset_index(drop=True)


def mastery_trend(path=None) -> pd.DataFrame:
    """Mastery (%) of each skill after each session in which it was practised, from the stored mastery events."""
    ev = tracker.mastery_events(path)
    if ev.empty:
        return pd.DataFrame()
    last = ev.sort_values("id").groupby(["session_id", "skill"]).tail(1)
    out = last[["session_id", "skill", "after"]].assign(mastery=lambda d: d["after"] * 100).drop(columns="after")
    s = tracker.sessions(path).set_index("id")
    out["label"] = out["session_id"].map(s["started"]).dt.strftime("%d %b %H:%M") + " (#" + out["session_id"].astype(str) + ")"
    return out.sort_values("session_id").reset_index(drop=True)


# ------------------------------------------------------------------ question-level history
def question_history(path=None, role=None, category=None, skill=None, difficulty=None, score_range=None, date_from=None, date_to=None, text=None) -> pd.DataFrame:
    a = tracker.answers(path)
    if a.empty:
        return a
    a = a[a["answer"].notna()].copy()
    a["when"] = pd.to_datetime(a["ts"], unit="s")
    if role: a = a[a["role"] == role]
    if category: a = a[a["qtype"] == category]
    if skill: a = a[a["skill"] == skill]
    if difficulty: a = a[a["difficulty"] == difficulty]
    if score_range: a = a[(a["score"] >= score_range[0]) & (a["score"] <= score_range[1])]
    if date_from: a = a[a["when"].dt.date >= date_from]
    if date_to: a = a[a["when"].dt.date <= date_to]
    if text: a = a[a["question"].fillna("").str.contains(text, case=False, regex=False)]
    return a.iloc[::-1]


# ------------------------------------------------------------------ repeated weaknesses
def weaknesses(path=None) -> list[dict]:
    """Statements about patterns in the saved answers.  A pattern needs >= MIN_ANSWERS answers spread over >= MIN_SESSIONS interviews."""
    a = tracker.answers(path)
    out = []
    if a.empty:
        return out
    a = a.assign(skill_name=a["skill"].fillna(a["topic"]).map(lambda t: disp(t) if isinstance(t, str) else None))
    try:
        mt = tracker.load_mastery_tracker(path)
    except Exception:
        mt = None
    for name, g in a.groupby("skill_name"):
        ns = g["session_id"].nunique()
        if len(g) >= MIN_ANSWERS and ns >= MIN_SESSIONS and g["score"].mean() < WEAK_BELOW:
            rec = mt.recommend(name) if mt is not None and name in getattr(mt, "skills", {}) else None
            out.append(dict(kind="skill", key=name, severity=float(g["score"].mean()), text=f"Your {name} answers have averaged {g['score'].mean():.0f}/100 across {ns} interviews ({len(g)} answers).", recommendation=rec))
    for qt, g in a.groupby("qtype"):
        ns = g["session_id"].nunique()
        if len(g) < MIN_ANSWERS or ns < MIN_SESSIONS:
            continue
        for col, lab in DIMS:
            v = pd.to_numeric(g[col], errors="coerce").dropna()
            if len(v) >= MIN_ANSWERS and v.mean() < WEAK_BELOW:
                out.append(dict(kind="dimension", key=f"{qt}:{lab}", severity=float(v.mean()),
                                text=f"You have repeatedly received low {lab.lower()} scores on {qt} questions (average {v.mean():.0f}/100 over {len(v)} answers in {ns} interviews).", recommendation=None))
    missed = defaultdict(set)
    for _, r in a.iterrows():
        for m in _j(r.get("missing_concepts"), []):
            missed[m].add(r["session_id"])
    for m, ss in sorted(missed.items(), key=lambda kv: -len(kv[1])):
        if len(ss) >= MIN_SESSIONS:
            out.append(dict(kind="concept", key=m, severity=100 - 10 * len(ss), text=f"You missed the concept \"{m}\" in {len(ss)} different interviews.", recommendation=f"Revise: {m}."))
    flagged = a[pd.to_numeric(a["n_unsupported"], errors="coerce").fillna(0) > 0]
    if flagged["session_id"].nunique() >= MIN_SESSIONS:
        out.append(dict(kind="claims", key="unsupported", severity=40, text=f"Answers with claims your resume does not support appeared in {flagged['session_id'].nunique()} interviews ({len(flagged)} answers).",
                        recommendation="Describe only experience that is on your resume, or add the real experience to it."))
    return sorted(out, key=lambda x: x["severity"])


# ------------------------------------------------------------------ dashboard
def dashboard_deltas(path=None) -> dict | None:
    """Latest vs previous saved session (None when no sessions)."""
    s = session_list(path)
    if s.empty:
        return None
    t = trend(path).set_index("session_id")
    def pack(r):
        tr = t.loc[r["id"]]
        return dict(id=int(r["id"]), date=r["date"], score=float(r["avg_score"]), readiness=None if pd.isna(r["readiness"]) else float(r["readiness"]),
                    grounding=float(tr["Evidence Grounding"]) if pd.notna(tr["Evidence Grounding"]) else None,
                    alignment=float(tr["Resume Alignment"]) if pd.notna(tr["Resume Alignment"]) else None,
                    technical=float(tr["Technical"]) if pd.notna(tr["Technical"]) else None, communication=float(tr["Communication"]) if pd.notna(tr["Communication"]) else None)
    latest = pack(s.iloc[0])
    prev = pack(s.iloc[1]) if len(s) > 1 else None
    return dict(latest=latest, previous=prev, n_sessions=int(len(s)), n_answers=int(s["questions_completed"].sum()))
