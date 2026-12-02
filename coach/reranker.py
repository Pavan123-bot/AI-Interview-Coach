"""Second-stage evidence reranking.

Pipeline:  question -> initial retrieval (hybrid BM25 + dense + skill boost, top-N)
                     -> semantic reranking (this module, uses the SAME embedder as retrieval)
                     -> final evidence selection (top-k after redundancy removal)

The reranker deliberately uses signals the first stage does not:
  * question-context similarity: the query is enriched with the question's reference key points before embedding
  * IDF-weighted concept coverage of the query by the evidence line (+ its project/company heading)
  * evidence specificity: concrete action/number lines beat bare tech-stack lists and headings
  * section prior that depends on the question type
  * Maximal Marginal Relevance so the final set is not four near-duplicate lines
Each result keeps text, section, page, the initial retrieval score and the reranking score.
"""
from __future__ import annotations
import math
import re
import numpy as np
from .embeddings import cosine
from .text_utils import content_stems, stem
from .retriever import _QUERY_STOP
from .taxonomy import are_related

_ACTION = re.compile(r"\b(built|developed|designed|implemented|created|led|automated|improved|reduced|increased|deployed|trained|analy[sz]ed|optimi[sz]ed|migrated|launched|achieved|delivered|engineered|integrated|evaluated)\b", re.I)
_TECH_LIST = re.compile(r"^(?:technologies|tech stack|tools|skills|stack)\s*:", re.I)
_SECTION_PRIOR = {
    "technical": {"experience": 1.0, "projects": 1.0, "skills": 0.45, "summary": 0.4, "certifications": 0.5, "education": 0.3},
    "scenario": {"experience": 1.0, "projects": 1.0, "skills": 0.4, "summary": 0.4, "certifications": 0.5, "education": 0.3},
    "project": {"projects": 1.0, "experience": 0.9, "summary": 0.3, "skills": 0.2, "certifications": 0.2, "education": 0.2},
    "behavioral": {"experience": 1.0, "projects": 1.0, "summary": 0.4, "skills": 0.1, "certifications": 0.3, "education": 0.2},
    "hr": {"summary": 1.0, "experience": 0.8, "projects": 0.8, "education": 0.6, "skills": 0.3, "certifications": 0.5},
}
WEIGHTS = dict(semantic=0.28, coverage=0.27, specificity=0.10, section=0.10, skill=0.10, initial=0.15)   # `initial` = normalised first-stage score (standard two-stage blend)


class EvidenceReranker:
    def __init__(self, retriever, lam: float = 0.75, weights: dict | None = None):
        self.r = retriever
        self.lam = lam
        self.w = weights or WEIGHTS
        self._stems = [content_stems(f"{e.heading} {e.text}") for e in retriever.items]
        n = max(1, len(self._stems))
        df: dict[str, int] = {}
        for st in self._stems:
            for t in st:
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def _specificity(self, e) -> float:
        s = 0.0
        if _ACTION.search(e.text):
            s += 0.5
        if e.numbers:
            s += 0.25
        if 5 <= len(e.text.split()) <= 40:
            s += 0.25
        if _TECH_LIST.match(e.text) or e.text == e.heading:
            s *= 0.3
        return min(1.0, s)

    def rerank(self, query: str, candidates: list[dict], k: int = 4, qtype: str = "technical", keypoints: list[str] | None = None,
               skill: str | None = None) -> list[dict]:
        if not candidates:
            return []
        idx = {id(e): i for i, e in enumerate(self.r.items)}
        boiler = {stem(w) for w in _QUERY_STOP} | {"took", "describ", "without", "ask", "tell"}      # interview boilerplate carries no matching signal
        clean_q = " ".join(w for w in query.split() if stem(w.strip(".,?!").lower()) not in boiler and w.strip(".,?!").lower() not in _QUERY_STOP) or query
        enriched = clean_q + " " + " ".join(keypoints or [])
        qv = self.r.emb.encode(enriched).astype("float32")
        top_init = max(c["score"] for c in candidates) or 1.0
        q_stems = content_stems(query) | (content_stems(" ".join(keypoints or [])) if keypoints else set())
        q_stems = {t for t in q_stems if t not in boiler} or q_stems
        q_w = {t: self._idf.get(t, 1.0) for t in q_stems}
        q_total = sum(q_w.values()) or 1.0
        prior = _SECTION_PRIOR.get(qtype, _SECTION_PRIOR["technical"])
        scored = []
        for c in candidates:
            e = c["evidence"]; i = idx[id(e)]
            sem = float(cosine(qv, self.r._vecs[i:i + 1]).ravel()[0])
            cov = sum(q_w[t] for t in q_stems if t in self._stems[i]) / q_total
            sk = 1.0 if (skill and skill in e.skills) else (0.4 if skill and any(are_related(skill, s) for s in e.skills) else 0.0)
            rs = (self.w["semantic"] * max(0.0, min(1.0, sem * 1.6)) + self.w["coverage"] * min(1.0, cov * 2.0) + self.w["specificity"] * self._specificity(e)
                  + self.w["section"] * prior.get(e.section, 0.3) + self.w["skill"] * sk + self.w["initial"] * (c["score"] / top_init))
            if e.text == e.heading:                       # a bare project/company heading carries no claim content: select it only if nothing else exists
                rs -= 0.25
            scored.append(dict(c, rerank_score=float(rs), _i=i))
        # Maximal Marginal Relevance: pick high-scoring lines that are not redundant with already chosen ones
        chosen, rest = [], sorted(scored, key=lambda d: -d["rerank_score"])
        while rest and len(chosen) < k:
            if not chosen:
                best = rest[0]
            else:
                def mmr(d):
                    red = max(float(cosine(self.r._vecs[d["_i"]:d["_i"] + 1], self.r._vecs[ch["_i"]:ch["_i"] + 1]).ravel()[0]) for ch in chosen)
                    return self.lam * d["rerank_score"] - (1 - self.lam) * red
                best = max(rest, key=mmr)
            chosen.append(best); rest.remove(best)
        out = []
        for rank, d in enumerate(chosen, 1):
            e = d["evidence"]
            out.append(dict(evidence=e, text=e.text, section=e.section, page=getattr(e, "page", 1), retrieval_score=d["score"], rerank_score=round(d["rerank_score"], 4),
                            score=d["rerank_score"], final_rank=rank, initial_rank=next(j for j, c in enumerate(candidates, 1) if c["evidence"] is e),
                            skill_match=d.get("skill_match", False)))
        return out
