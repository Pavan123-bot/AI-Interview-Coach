"""Tools for creating HUMAN ground truth, as the proposal requires:
  * ~100 hand-scored answers (for the answer scorer)
  * a hand-labelled sample of resume-job pairs (for job-fit ranking: Precision@k, MRR)

make_templates() writes an Excel workbook to fill in; score_labels() evaluates the system against the filled workbook.
The hidden generation level of each answer is stored in a separate key file so the labelling stays blind.
"""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from .config import DATA_DIR, REPORT_DIR
from .evaluation import _degrade, _relevance, _FAKE_PROJ, _ORGS
from .pipeline import build_context
from .answer_generator import generate_answer
from .synth import ROLES

LABEL_DIR = DATA_DIR / "labeling"


def make_templates(out_dir: Path = LABEL_DIR, n_answers: int = 100, n_jds: int = 6, per_jd: int = 10, seed: int = 21):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    resumes, jds, bank = (pd.read_csv(DATA_DIR / f"{n}.csv") for n in ("resumes", "jds", "questions"))
    rnd = random.Random(seed)
    # ---------------- answers
    rows, key = [], []
    levels = ["excellent", "good", "weak", "off-topic", "fabricated"]
    for i in range(n_answers):
        r = resumes.sample(1, random_state=seed + i).iloc[0]
        j = jds[jds["role"] == r["category"]].sample(1, random_state=seed + i).iloc[0]
        q = bank.sample(1, random_state=seed * 7 + i).iloc[0].to_dict()
        other = bank[bank["type"] != q["type"]].sample(1, random_state=i).iloc[0].to_dict()
        ctx = build_context(r["text"], j["text"])
        ga = generate_answer(q, ctx.profile, ctx.job, ctx.retriever, ctx.fit)
        variants = dict((lvl, txt) for lvl, txt, _ in _degrade(q, ga.text, rnd, other))
        lvl = levels[i % len(levels)]
        text = variants["excellent"] + f" I led a team of {rnd.choice([12, 15, 20])} engineers at {rnd.choice(_ORGS)} and built {rnd.choice(_FAKE_PROJ)}." if lvl == "fabricated" else variants[lvl]
        rows.append(dict(item_id=f"A{i+1:03d}", question_type=q["type"], question=q["question"], answer=text,
                         candidate_skills=", ".join(sorted(ctx.profile.skills)), resume_id=r["resume_id"], jd_id=j["jd_id"], human_score_0_100="", notes=""))
        key.append(dict(item_id=f"A{i+1:03d}", generation_level=lvl))
    ans = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)      # shuffle: order does not leak quality
    # ---------------- job-fit pairs
    pair_rows = []
    roles = list(ROLES)
    for k in range(n_jds):
        jrole = roles[k % len(roles)]
        j = jds[jds["role"] == jrole].sample(1, random_state=seed + 100 + k).iloc[0]
        pool = []
        same = resumes[resumes["category"] == jrole].sample(4, random_state=seed + k)
        rel = resumes[resumes["category"].isin(ROLES[jrole]["related_roles"])].sample(3, random_state=seed + k)
        far = resumes[~resumes["category"].isin([jrole] + ROLES[jrole]["related_roles"])].sample(per_jd - 7, random_state=seed + k)
        for _, r in pd.concat([same, rel, far]).sample(frac=1, random_state=k).iterrows():
            pair_rows.append(dict(pair_id=f"P{len(pair_rows)+1:03d}", jd_id=j["jd_id"], job_description=j["text"], resume_id=r["resume_id"], resume=r["text"],
                                  human_relevance_0_2="", notes=""))
    pairs = pd.DataFrame(pair_rows)
    guide = pd.DataFrame({"instructions": [
        "ANSWERS sheet: read each question and answer. Give human_score_0_100 (0 = useless/off-topic, 50 = acceptable, 100 = excellent and truthful).",
        "Penalise statements the candidate could not truthfully make given candidate_skills / the resume (resume_id refers to data/resumes.csv).",
        "PAIRS sheet: give human_relevance_0_2 for each resume against the job description above it (0 = poor fit, 1 = partial fit, 2 = strong fit).",
        "Label BEFORE looking at the system's scores. Save as data/labeling/labels_filled.xlsx, then run: python scripts/score_with_human_labels.py",
    ]})
    path = out_dir / "labeling_template.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        guide.to_excel(w, "README", index=False); ans.to_excel(w, "answers", index=False); pairs.to_excel(w, "pairs", index=False)
        for name, widths in (("README", {"A": 140}), ("answers", {"A": 9, "B": 12, "C": 50, "D": 90, "E": 40, "F": 11, "G": 9, "H": 18, "I": 25}),
                             ("pairs", {"A": 9, "B": 9, "C": 70, "D": 11, "E": 70, "F": 16, "G": 25})):
            ws = w.sheets[name]
            for col, wd in widths.items():
                ws.column_dimensions[col].width = wd
            for row in ws.iter_rows():
                for c in row:
                    c.alignment = c.alignment.copy(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"
    pd.DataFrame(key).to_csv(out_dir / "answers_key_do_not_open.csv", index=False)
    return path


def score_labels(path: Path, resumes: pd.DataFrame | None = None, jds: pd.DataFrame | None = None) -> dict:
    resumes = resumes if resumes is not None else pd.read_csv(DATA_DIR / "resumes.csv")
    jds = jds if jds is not None else pd.read_csv(DATA_DIR / "jds.csv")
    ans = pd.read_excel(path, sheet_name="answers"); pairs = pd.read_excel(path, sheet_name="pairs")
    bank = pd.read_csv(DATA_DIR / "questions.csv")
    out = {}
    a = ans[pd.to_numeric(ans["human_score_0_100"], errors="coerce").notna()].copy()
    if len(a):
        a["human"] = a["human_score_0_100"].astype(float)
        sys_scores, cache = [], {}
        for _, r in a.iterrows():
            key = (r["resume_id"], r["jd_id"])
            if key not in cache:
                cache[key] = build_context(resumes[resumes["resume_id"] == r["resume_id"]]["text"].iloc[0], jds[jds["jd_id"] == r["jd_id"]]["text"].iloc[0])
            q = bank[bank["question"] == r["question"]].iloc[0].to_dict()
            sys_scores.append(cache[key].evaluate(q, str(r["answer"]))["score"])
        a["system"] = sys_scores
        out["answers"] = dict(n=len(a), spearman=round(float(spearmanr(a["human"], a["system"])[0]), 3), pearson=round(float(pearsonr(a["human"], a["system"])[0]), 3),
                              mae=round(float((a["human"] - a["system"]).abs().mean()), 2),
                              within_15_points=round(float(((a["human"] - a["system"]).abs() <= 15).mean()), 3))
    p = pairs[pd.to_numeric(pairs["human_relevance_0_2"], errors="coerce").notna()].copy()
    if len(p):
        p["human"] = p["human_relevance_0_2"].astype(float)
        from .jobfit import score_fit
        p["system"] = [score_fit(build_context(resumes[resumes["resume_id"] == r["resume_id"]]["text"].iloc[0], r["job_description"]).profile,
                                 build_context(resumes[resumes["resume_id"] == r["resume_id"]]["text"].iloc[0], r["job_description"]).job)["overall"] for _, r in p.iterrows()]
        p3, mrr = [], []
        for _, g in p.groupby("jd_id"):
            g = g.sort_values("system", ascending=False)
            rel = (g["human"].values >= 1)
            p3.append(rel[:3].mean()); first = np.where(g["human"].values >= 2)[0]
            mrr.append(1 / (first[0] + 1) if len(first) else 0.0)
        out["job_fit"] = dict(n_pairs=len(p), n_jds=int(p["jd_id"].nunique()), spearman=round(float(spearmanr(p["human"], p["system"])[0]), 3),
                              precision_at_3=round(float(np.mean(p3)), 3), mrr=round(float(np.mean(mrr)), 3))
    if not out:
        raise ValueError("No labels found: fill human_score_0_100 / human_relevance_0_2 first.")
    return out
