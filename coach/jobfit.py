"""Explainable candidate-job compatibility scoring."""
from __future__ import annotations
import re
import numpy as np
from .taxonomy import are_related, SKILLS, is_technical
from .embeddings import get_embedder, cosine
from .resume_parser import CandidateProfile
from .job_parser import JobProfile

WEIGHTS = dict(required=0.36, preferred=0.09, projects=0.12, responsibilities=0.10, text_similarity=0.15, experience=0.10, education=0.08)
_DEGREE = re.compile(r"\b(b\.?\s?tech|b\.?\s?e\b|bachelor|b\.?sc|bca|m\.?\s?tech|m\.?sc|mca|mba|master|phd|diploma|degree)\b", re.I)


def classify_skill(skill: str, prof: CandidateProfile):
    """Return (status, evidence_level, via) where status in matched/partial/missing."""
    if skill in prof.skills:
        secs = prof.skill_sections.get(skill, set())
        backed = bool(secs & {"experience", "projects"})
        return "matched", (1.0 if backed else 0.85), ("demonstrated in experience/projects" if backed else "listed in skills only")
    rel = [s for s in prof.skills if are_related(skill, s)]
    if rel:
        return "partial", 0.5, "related skill: " + ", ".join(sorted(rel)[:3])
    return "missing", 0.0, ""


def _coverage(weights: dict, prof: CandidateProfile):
    rows, num, den = [], 0.0, 0.0
    for sk, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        status, lvl, via = classify_skill(sk, prof)
        rows.append(dict(skill=sk, weight=w, status=status, credit=lvl, note=via))
        num += w * lvl
        den += w
    return (num / den if den else 1.0), rows


def _cached(prof, key, texts):
    cache = prof.__dict__.setdefault("_emb_cache", {})
    if key not in cache:
        cache[key] = get_embedder().encode(texts)
    return cache[key]


def _semantic_projects(prof: CandidateProfile, job: JobProfile):
    emb = get_embedder()
    job_text = " ".join(job.responsibilities) + " " + " ".join(list(job.required) + list(job.preferred))
    cand = [p["name"] + ". " + p["text"] for p in prof.projects] or [e.text for e in prof.evidence if e.section == "experience"]
    if not cand or not job_text.strip():
        return 0.0
    sims = cosine(_cached(prof, "proj", cand), emb.encode(job_text)).ravel()
    return float(np.clip((sims.max() * 0.7 + sims.mean() * 0.3) * 2.2, 0, 1))


def _semantic_resp(prof: CandidateProfile, job: JobProfile):
    emb = get_embedder()
    if not job.responsibilities or not prof.evidence:
        return 0.5
    ev = _cached(prof, "ev", [e.text for e in prof.evidence])
    rs = emb.encode(job.responsibilities)
    best = cosine(rs, ev).max(axis=1)
    return float(np.clip(best.mean() * 2.8, 0, 1))


def _text_similarity(prof: CandidateProfile, job: JobProfile):
    emb = get_embedder()
    rv = _cached(prof, "doc", [prof.raw_text[:4000]])
    jv = emb.encode(job.raw_text[:4000])
    return float(np.clip(cosine(rv, jv).ravel()[0] * 1.3, 0, 1))


def score_fit(prof: CandidateProfile, job: JobProfile) -> dict:
    req_cov, req_rows = _coverage(job.required, prof)
    pref_cov, pref_rows = _coverage(job.preferred, prof)
    proj = _semantic_projects(prof, job)
    resp = _semantic_resp(prof, job)
    exp = 1.0 if job.years_required <= 0 else min(1.0, (prof.years_experience + 0.5) / job.years_required)
    edu = 1.0 if _DEGREE.search(" ".join(prof.education) or prof.raw_text) else 0.4
    parts = dict(required=req_cov, preferred=pref_cov, projects=proj, responsibilities=resp, text_similarity=_text_similarity(prof, job),
                 experience=exp, education=edu)
    # if JD lists no preferred skills, redistribute that weight to required
    w = dict(WEIGHTS)
    if not job.preferred:
        w["required"] += w.pop("preferred"); parts.pop("preferred")
    overall = sum(w[k] * parts[k] for k in w)
    for r in req_rows:
        r["kind"] = "required"
    for r in pref_rows:
        r["kind"] = "preferred"
    rows = req_rows + pref_rows
    matched = [r for r in rows if r["status"] == "matched"]
    partial = [r for r in rows if r["status"] == "partial"]
    missing = [r for r in rows if r["status"] == "missing"]
    label = "Strong fit" if overall >= 0.75 else "Good fit" if overall >= 0.6 else "Partial fit" if overall >= 0.45 else "Low fit"
    expl = [f"{len(matched)} of {len(rows)} job skills matched, {len(partial)} partially matched, {len(missing)} missing."]
    top_missing = [r["skill"] for r in missing if r["kind"] == "required"][:5]
    if top_missing:
        expl.append("Missing required skills: " + ", ".join(top_missing) + ".")
    if job.years_required and prof.years_experience < job.years_required:
        expl.append(f"Job asks for {job.years_required:g}+ years; resume shows about {prof.years_experience:g}.")
    return dict(overall=round(overall * 100, 1), label=label, components={k: round(v * 100, 1) for k, v in parts.items()},
                weights=w, matched=matched, partial=partial, missing=missing, rows=rows, explanation=expl)


def quick_skill_score(candidate_skills, job_weights: dict) -> float:
    """Cheap score used for ranking experiments (skills only)."""
    num = den = 0.0
    for sk, w in job_weights.items():
        den += w
        if sk in candidate_skills:
            num += w
        elif any(are_related(sk, c) for c in candidate_skills):
            num += 0.5 * w
    return num / den if den else 0.0
