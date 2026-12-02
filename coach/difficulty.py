"""Proxy difficulty labels (proposal: "difficulty labels come from proxy signals such as question type, length and
average answer score").

The hand-labelled difficulty in the bundled question bank is used when present.  For questions without a label
(custom questions, real question datasets) this module estimates a difficulty from:

* question type prior (technical > project > behavioural > HR)
* length of the question and number of reference key points
* topic family (ML / systems / DevOps topics are harder than tools / languages)
* presence of advanced-concept words (scale, trade-off, distributed, production, drift, ...)
* observed average answer score for the question, once enough attempts are logged (hard questions get low scores)
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .config import DIFFICULTY_LEVELS
from .taxonomy import extract_skills, skill_family

TYPE_PRIOR = {"hr": 0.20, "behavioral": 0.40, "project": 0.50, "scenario": 0.55, "technical": 0.50}
FAMILY_PRIOR = {"ml": 0.80, "cs": 0.75, "devops": 0.70, "cloud": 0.65, "data": 0.50, "database": 0.55, "web": 0.50, "language": 0.40, "tools": 0.30,
                "process": 0.25, "business": 0.30, "soft": 0.20, "other": 0.45}
ADVANCED = re.compile(r"\b(scal\w*|trade-?offs?|distributed|production|drift|concurren\w*|architect\w*|optimi[sz]\w*|internals?|vanishing|attention|"
                      r"consisten\w*|latency|throughput|rate limit\w*|monitor\w*|garbage|partition\w*|idempoten\w*|ten times|millions?|design a|how would you design)\b", re.I)
BASIC = re.compile(r"\b(what is|difference between|define|list|name|basic|tell me about yourself|what are your)\b", re.I)
THRESHOLDS = (0.38, 0.55, 0.72)          # fixed up-front (not fitted to the hand labels)


def proxy_score(question: str, qtype: str, skill: str = "", key_points: str = "", observed_mean_score: float | None = None, n_observed: int = 0) -> float:
    words = len(question.split())
    n_kp = len([k for k in str(key_points).split(";") if k.strip()])
    fam = skill_family(skill) if qtype == "technical" else {"hr": "soft", "behavioral": "soft", "project": "other", "scenario": "other"}.get(qtype, "other")
    if qtype == "technical" and not skill:
        sk = list(extract_skills(question))
        fam = skill_family(sk[0]) if sk else "other"
    s = (0.30 * TYPE_PRIOR.get(qtype, 0.5)
         + 0.20 * FAMILY_PRIOR.get(fam, 0.45)
         + 0.15 * min(1.0, max(0.0, (words - 6) / 14))
         + 0.15 * min(1.0, n_kp / 7)
         + 0.20 * min(1.0, 0.45 * len(ADVANCED.findall(question + " " + str(key_points))) + (0 if not BASIC.search(question) else -0.25) + 0.2))
    s = float(np.clip(s, 0, 1))
    if observed_mean_score is not None and n_observed >= 3:
        w = min(0.4, 0.1 * n_observed)                 # observed performance gradually outweighs the prior
        s = (1 - w) * s + w * float(np.clip(1 - observed_mean_score / 100.0, 0, 1))
    return s


def level_from_score(s: float) -> str:
    return DIFFICULTY_LEVELS[int(np.searchsorted(THRESHOLDS, s))]


def estimate_difficulty(question: str, qtype: str, skill: str = "", key_points: str = "", observed_mean_score=None, n_observed=0) -> dict:
    s = proxy_score(question, qtype, skill, key_points, observed_mean_score, n_observed)
    return dict(score=round(s, 3), level=level_from_score(s))


def fill_missing_difficulty(bank: pd.DataFrame) -> pd.DataFrame:
    """Return the bank with a `difficulty` for every row (proxy label where missing)."""
    bank = bank.copy()
    if "difficulty" not in bank.columns:
        bank["difficulty"] = np.nan
    for c, default in (("skill", ""), ("key_points", "")):
        if c not in bank.columns:
            bank[c] = default
    miss = bank["difficulty"].isna()
    if miss.any():
        bank.loc[miss, "difficulty"] = [level_from_score(proxy_score(r.question, r.type, str(r.skill), str(r.key_points))) for r in bank[miss].itertuples()]
    bank["difficulty_source"] = np.where(miss, "proxy", "hand-labelled")
    return bank


def calibrate_with_history(bank: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Blend the proxy difficulty with observed average scores from the progress database."""
    out = bank.copy()
    if answers is None or answers.empty:
        out["proxy_level"] = [level_from_score(proxy_score(r.question, r.type, str(r.skill), str(r.key_points))) for r in out.itertuples()]
        return out
    agg = answers.groupby("qid")["score"].agg(["mean", "size"])
    levels, scores = [], []
    for r in out.itertuples():
        m, n = (agg.loc[r.qid, "mean"], int(agg.loc[r.qid, "size"])) if r.qid in agg.index else (None, 0)
        s = proxy_score(r.question, r.type, str(r.skill), str(r.key_points), m, n)
        scores.append(round(s, 3)); levels.append(level_from_score(s))
    out["proxy_score"], out["proxy_level"] = scores, levels
    return out


def evaluate_against_labels(bank: pd.DataFrame) -> dict:
    """Agreement of proxy levels with the hand-assigned difficulty labels."""
    from scipy.stats import spearmanr
    idx = {n: i for i, n in enumerate(DIFFICULTY_LEVELS)}
    sc = np.array([proxy_score(r.question, r.type, str(r.skill), str(r.key_points)) for r in bank.itertuples()])
    pred = np.array([idx[level_from_score(s)] for s in sc])
    gold = bank["difficulty"].map(idx).values
    return dict(n=len(bank), spearman=round(float(spearmanr(sc, gold)[0]), 3), exact=round(float((pred == gold).mean()), 3),
                within_one=round(float((np.abs(pred - gold) <= 1).mean()), 3), mean_abs_level_error=round(float(np.abs(pred - gold).mean()), 3),
                by_type={t: round(float(spearmanr(sc[bank["type"] == t], gold[bank["type"] == t])[0]), 3) for t in bank["type"].unique()
                         if (bank["type"] == t).sum() > 5})
