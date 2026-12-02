"""Deterministic question selection from the bank.

Inputs: target role, interview mode, difficulty, candidate skills, previous performance (mastery by topic) and the
questions already asked.  The same inputs always give the same output (ties are broken by qid; an optional seed only
shuffles equal-score candidates reproducibly).  Used by AdaptiveSession and by `plan_interview` (a fixed question list).
"""
from __future__ import annotations
import pandas as pd
from . import config
from .roles import role_weight
from .validation import validate_mode, validate_role, validate_difficulty, validate_question_count
from .logging_setup import get_logger

log = get_logger("selector")
LEVEL_IDX = {n: i for i, n in enumerate(config.DIFFICULTY_LEVELS)}


def topic_of(row) -> str:
    """Mastery topic of a question: its skill for technical/scenario, else its type."""
    return row["skill"] if row["type"] in ("technical", "scenario") else row["type"]


def mode_pool(bank: pd.DataFrame, mode: str) -> pd.DataFrame:
    validate_mode(mode)
    return bank[bank["type"].isin(config.MODE_TYPES[mode])]


def score_candidates(pool: pd.DataFrame, *, role: str | None = None, target_level: int = 1, candidate_skills=None,
                     job_weights: dict | None = None, mastery: dict | None = None) -> pd.DataFrame:
    """Priority score per question (higher = better next question).  Components are returned for transparency."""
    candidate_skills, job_weights, mastery = candidate_skills or {}, job_weights or {}, mastery or {}
    df = pool.copy()
    if df.empty:
        return df
    df["lvl"] = df["difficulty"].map(LEVEL_IDX)
    df["s_difficulty"] = 1.0 - (df["lvl"] - target_level).abs() / 3.0
    df["s_role"] = [role_weight(role, s) for s in df["skill"]]
    df["s_job"] = [min(1.0, job_weights.get(s, 0.0)) for s in df["skill"]]
    df["s_cand"] = [1.0 if s in candidate_skills else 0.0 for s in df["skill"]]
    # weaker topics are practised first (default mastery 0.5 = unknown)
    df["s_weak"] = [1.0 - mastery.get(topic_of(r), 0.5) for _, r in df.iterrows()]
    df["priority"] = (0.40 * df["s_difficulty"] + 0.20 * df["s_role"] + 0.15 * df["s_job"] + 0.10 * df["s_cand"] + 0.15 * df["s_weak"]).round(6)
    return df


def pick_best(df: pd.DataFrame, seed: int = 0) -> dict | None:
    if df.empty:
        return None
    top = df[df["priority"] >= df["priority"].max() - 1e-9].sort_values("qid")
    row = top.iloc[seed % len(top)]
    return row.to_dict()


def plan_interview(bank: pd.DataFrame, *, mode: str, role: str, n: int, difficulty: str | None = None, candidate_skills=None,
                   job_weights: dict | None = None, seed: int = 0) -> list[dict]:
    """A fixed list of n questions for a mode/role.  Mixed mode cycles through the question types."""
    validate_mode(mode); validate_role(role); n = validate_question_count(n)
    target = LEVEL_IDX[validate_difficulty(difficulty)] if difficulty else 1
    pool = mode_pool(bank, mode)
    types = config.MODE_TYPES[mode]
    asked, out, mastery = set(), [], {}
    for i in range(n):
        want = types[i % len(types)]
        cand = pool[(pool["type"] == want) & ~pool["qid"].isin(asked)]
        if cand.empty:
            cand = pool[~pool["qid"].isin(asked)]
        if cand.empty:
            break
        q = pick_best(score_candidates(cand, role=role, target_level=target, candidate_skills=candidate_skills, job_weights=job_weights, mastery=mastery), seed)
        asked.add(q["qid"]); out.append(q)
    log.info("planned %d/%d questions: mode=%s role=%s difficulty=%s", len(out), n, mode, role, difficulty)
    return out
