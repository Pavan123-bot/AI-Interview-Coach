"""Personalised preparation recommendations and the interview-readiness score."""
from __future__ import annotations
import numpy as np
import pandas as pd


def recommend(fit: dict | None, mastery_df: pd.DataFrame | None, bank: pd.DataFrame, top_n: int = 6):
    """Rank study topics by (job weight x gap)."""
    items = {}
    if fit:
        for r in fit["missing"]:
            items.setdefault(r["skill"], dict(topic=r["skill"], priority=0, reasons=[]))
            items[r["skill"]]["priority"] += r["weight"] * 1.0
            items[r["skill"]]["reasons"].append(f"{r['kind']} job skill missing from your resume")
        for r in fit["partial"]:
            items.setdefault(r["skill"], dict(topic=r["skill"], priority=0, reasons=[]))
            items[r["skill"]]["priority"] += r["weight"] * 0.5
            items[r["skill"]]["reasons"].append("only a related skill found: strengthen it")
    if mastery_df is not None and len(mastery_df):
        for _, r in mastery_df.iterrows():
            if r["attempts"] and r["mastery"] < 60:
                items.setdefault(r["topic"], dict(topic=r["topic"], priority=0, reasons=[]))
                items[r["topic"]]["priority"] += (1 - r["mastery"] / 100) * (0.6 + r["job_weight"])
                items[r["topic"]]["reasons"].append(f"mock-interview mastery is {r['mastery']:.0f}%")
    out = []
    for it in sorted(items.values(), key=lambda x: -x["priority"])[:top_n]:
        qs = bank[(bank["skill"] == it["topic"]) | (bank["type"] == it["topic"])]
        pts = []
        for kp in qs["key_points"].head(2):
            pts += [p.strip() for p in str(kp).split(";")][:3]
        out.append(dict(topic=it["topic"], priority=round(it["priority"], 2), why="; ".join(dict.fromkeys(it["reasons"])),
                        practice_questions=qs["question"].head(2).tolist(), study_checklist=pts[:5]))
    return out


def readiness(history: list, fit: dict | None, mastery_df: pd.DataFrame | None):
    """Interview readiness 0-100 from recent answer quality, job fit, mastery of required skills, honesty and trend."""
    if not history:
        return dict(score=None, label="No answers yet", parts={})
    scores = [h["score"] for h in history]
    recent = float(np.mean(scores[-5:]))
    flagged_rate = float(np.mean([h["flagged"] > 0 for h in history]))
    honesty = 100 * (1 - flagged_rate)
    trend = 50.0
    if len(scores) >= 4:
        half = len(scores) // 2
        trend = float(np.clip(50 + (np.mean(scores[half:]) - np.mean(scores[:half])) * 2, 0, 100))
    fit_s = fit["overall"] if fit else 50.0
    mast = 50.0
    if mastery_df is not None and len(mastery_df):
        w = mastery_df[mastery_df["job_weight"] > 0]
        if len(w):
            mast = float(np.average(w["mastery"], weights=w["job_weight"]))
    parts = dict(answer_quality=recent, job_fit=fit_s, skill_mastery=mast, honesty=honesty, improvement=trend)
    score = 0.40 * recent + 0.20 * fit_s + 0.20 * mast + 0.10 * honesty + 0.10 * trend
    label = "Interview ready" if score >= 75 else "Almost there" if score >= 60 else "Needs practice" if score >= 45 else "Early stage"
    return dict(score=round(score, 1), label=label, parts={k: round(v, 1) for k, v in parts.items()})
