"""Loads datasets.  Real CSVs placed in data/external/ override the synthetic ones.

Expected optional files (any subset):
  data/external/resumes.csv     columns: Category, Resume_str  (Kaggle "Resume Dataset" style) or category,text
  data/external/jobs.csv        columns: title/role, description/text
  data/external/questions.csv   columns: question, type (technical|hr|behavioral|project|scenario)
"""
from __future__ import annotations
import pandas as pd
from .config import DATA_DIR, QUESTION_TYPES
from . import synth

_EXT = DATA_DIR / "external"


def _pick(df, names):
    for n in names:
        for c in df.columns:
            if c.lower() == n:
                return c
    return None


def _load_external_resumes():
    p = _EXT / "resumes.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cat, txt = _pick(df, ["category", "label"]), _pick(df, ["resume_str", "text", "resume"])
    if not (cat and txt):
        return None
    out = pd.DataFrame({"resume_id": [f"E{i:05d}" for i in range(len(df))], "category": df[cat], "text": df[txt].astype(str)})
    out["years_experience"] = 0
    out["source"] = "external"
    return out


def _load_external_jobs():
    p = _EXT / "jobs.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    role, txt = _pick(df, ["title", "role", "job_title"]), _pick(df, ["description", "text", "job_description"])
    if not (role and txt):
        return None
    out = pd.DataFrame({"jd_id": [f"EJ{i:05d}" for i in range(len(df))], "role": df[role], "text": df[txt].astype(str)})
    out["source"] = "external"
    return out


def _load_external_questions():
    p = _EXT / "questions.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    q, t = _pick(df, ["question"]), _pick(df, ["type", "category"])
    if not (q and t):
        return None
    out = pd.DataFrame({"type": df[t].str.lower().str.strip(), "question": df[q].astype(str)})
    out = out[out["type"].isin(QUESTION_TYPES)]
    out["source"] = "external"
    return out


def load_all(use_cache_csv: bool = True) -> dict:
    qb = synth.build_question_bank()
    tq = synth.build_training_questions()
    jds = synth.build_job_descriptions()
    res = synth.build_resumes()
    ext_q, ext_r, ext_j = _load_external_questions(), _load_external_resumes(), _load_external_jobs()
    if ext_q is not None:
        tq = pd.concat([tq, ext_q], ignore_index=True)
    return {"questions": qb, "train_questions": tq, "jds": jds, "resumes": res,
            "external_resumes": ext_r, "external_jobs": ext_j}
