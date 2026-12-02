"""Multi-dimensional answer evaluation (relevance, completeness, STAR, resume/JD alignment, evidence, clarity)."""
from __future__ import annotations
import re
import numpy as np
from .text_utils import content_stems, split_sentences, tokens
from .taxonomy import extract_skills
from .embeddings import get_embedder, cosine
from .resume_parser import CandidateProfile
from .job_parser import JobProfile
from .claim_detector import ClaimDetector

_S = re.compile(r"\b(when|while|during|at my|in my|last (?:year|semester)|in (?:a|the|our) (?:project|team|company|internship)|situation|challenge|faced|was working)\b", re.I)
_T = re.compile(r"\b(task|responsible|goal|objective|needed to|had to|my role|assigned|aim(?:ed)? to|expected to)\b", re.I)
_A = re.compile(r"\b(i (?:built|developed|designed|implemented|decided|created|wrote|led|organi[sz]ed|analy[sz]ed|automated|proposed|fixed|worked|talked|discussed|set up|used|started|broke)|action|my approach|step)\b", re.I)
_R = re.compile(r"\b(result|resulted|outcome|as a result|led to|improved|reduced|increased|achieved|saved|delivered|successfully|\d+\s*%|\d+x)\b", re.I)

WEIGHTS = {
    "technical": dict(relevance=.20, completeness=.35, resume_alignment=.10, jd_alignment=.10, evidence=.15, clarity=.10),
    "behavioral": dict(relevance=.12, completeness=.18, star=.30, resume_alignment=.08, evidence=.22, clarity=.10),
    "project": dict(relevance=.15, completeness=.25, star=.10, resume_alignment=.15, jd_alignment=.05, evidence=.20, clarity=.10),
    "scenario": dict(relevance=.20, completeness=.35, resume_alignment=.08, jd_alignment=.07, evidence=.15, clarity=.15),
    "hr": dict(relevance=.20, completeness=.25, resume_alignment=.15, jd_alignment=.15, evidence=.15, clarity=.10),
}


def keypoint_coverage(answer: str, key_points: list[str]):
    a_stems = content_stems(answer)
    covered, detail = 0.0, []
    for kp in key_points:
        ks = content_stems(kp)
        if not ks:
            continue
        frac = len(ks & a_stems) / len(ks)
        hit = frac >= 0.5 or (len(ks) <= 2 and frac >= 0.5)
        covered += 1.0 if hit else (0.5 if frac >= 0.34 else 0.0)
        detail.append((kp, hit, frac))
    return (covered / len(detail) if detail else 0.5), detail


def star_structure(answer: str):
    present = dict(situation=bool(_S.search(answer)), task=bool(_T.search(answer)), action=bool(_A.search(answer)), result=bool(_R.search(answer)))
    return sum(present.values()) / 4.0, present


def clarity_score(answer: str):
    n = len(tokens(answer, remove_stop=False))
    sents = split_sentences(answer)
    if n < 15:
        return 0.2
    if n < 30:
        return 0.55
    if n <= 220:
        base = 1.0
    else:
        base = max(0.5, 1.0 - (n - 220) / 400)
    avg = n / max(1, len(sents))
    if avg > 45:
        base *= 0.8
    return base


class AnswerEvaluator:
    def __init__(self, profile: CandidateProfile, job: JobProfile | None = None, detector: ClaimDetector | None = None):
        self.profile, self.job = profile, job
        self.emb = get_embedder()
        self.detector = detector or ClaimDetector(profile)
        self._ev_vecs = self.emb.encode([e.text for e in profile.evidence]) if profile.evidence else None
        self._jd_vec = None
        if job is not None:
            self._jd_vec = self.emb.encode(job.raw_text[:3000])

    def evaluate(self, question: dict, answer: str) -> dict:
        qtype = question.get("type", "technical")
        qtext = question["question"]
        kps = [p.strip() for p in str(question.get("key_points", "")).split(";") if p.strip()]
        answer = (answer or "").strip()
        comp = {}
        # relevance: question + key points vs answer (LSA cosine + lexical overlap)
        ref = qtext + " " + " ".join(kps)
        sim = float(cosine(self.emb.encode(answer or " "), self.emb.encode(ref)).ravel()[0])
        lex = len(content_stems(qtext + " " + " ".join(kps)) & content_stems(answer)) / max(1, len(content_stems(qtext + " " + " ".join(kps))))
        comp["relevance"] = float(np.clip(0.5 * min(1, sim * 1.8) + 0.5 * min(1, lex * 2.2), 0, 1))
        cov, detail = keypoint_coverage(answer, kps)
        comp["completeness"] = cov
        star, star_parts = star_structure(answer)
        if qtype in ("behavioral", "project"):
            comp["star"] = star
        # resume alignment: answer skills known to resume + semantic closeness to resume evidence
        a_sk = set(extract_skills(answer))
        if a_sk:
            known = len([s for s in a_sk if s in self.profile.skills]) / len(a_sk)
        else:
            known = 0.5
        if self._ev_vecs is not None and answer:
            s = float(cosine(self.emb.encode(answer), self._ev_vecs).max())
            comp["resume_alignment"] = float(np.clip(0.6 * known + 0.4 * min(1, s * 2.0), 0, 1))
        else:
            comp["resume_alignment"] = known
        # JD alignment
        if self.job is not None and answer:
            w = self.job.all_weights
            if w:
                hit = sum(wt for sk, wt in w.items() if sk in a_sk) / max(1e-9, sum(sorted(w.values(), reverse=True)[:6]))
                sj = float(cosine(self.emb.encode(answer), self._jd_vec).ravel()[0])
                comp["jd_alignment"] = float(np.clip(0.55 * min(1, hit) + 0.45 * min(1, sj * 2.0), 0, 1))
        # evidence / claims
        claims = self.detector.check_answer(answer) if answer else dict(results=[], n_personal=0, n_supported=0, n_partial=0, n_flagged=0, evidence_coverage=None, flagged=[])
        cov_e = claims["evidence_coverage"]
        comp["evidence"] = 0.6 if cov_e is None else cov_e
        comp["clarity"] = clarity_score(answer)
        w = {k: v for k, v in WEIGHTS[qtype].items() if k in comp}
        tot = sum(w.values())
        score = sum(comp[k] * w[k] for k in w) / tot * 100
        # fabricated content penalty
        penalty = min(30.0, 10.0 * claims["n_flagged"] + 3.0 * claims["n_partial"])
        score = max(0.0, score - penalty)
        if len(tokens(answer)) < 6:
            score = min(score, 15.0)
        # the six dimensions shown to users.  Definitions (all computed from the values above, none invented):
        #   technical = soft key-point coverage; completeness = share of reference key points fully covered (mean with STAR for behavioural/project);
        #   communication = clarity/length; evidence_grounding = share of personal claims backed by the resume.
        strict = (sum(1 for d in detail if d[1]) / len(detail)) if detail else comp["completeness"]
        completeness = (strict + comp.get("star", strict)) / 2 if qtype in ("behavioral", "project") else strict
        dims = dict(technical=comp["completeness"], relevance=comp["relevance"], completeness=completeness, communication=comp["clarity"],
                    resume_alignment=comp["resume_alignment"], evidence_grounding=comp["evidence"])
        return dict(score=round(score, 1), components={k: round(v * 100, 1) for k, v in comp.items()}, penalty=penalty, claims=claims,
                    dimensions={k: round(v * 100, 1) for k, v in dims.items()},
                    keypoints=detail, star=star_parts, feedback=self._feedback(qtype, comp, detail, star_parts, claims, a_sk))

    def _feedback(self, qtype, comp, detail, star_parts, claims, a_sk):
        good, improve = [], []
        missed = [d[0] for d in detail if not d[1]]
        hit = [d[0] for d in detail if d[1]]
        if hit:
            good.append("Covered: " + "; ".join(hit[:3]) + ".")
        if missed:
            improve.append("Add or expand: " + "; ".join(missed[:3]) + ".")
        if qtype in ("behavioral", "project") and "star" in comp:
            miss = [k.capitalize() for k, v in star_parts.items() if not v]
            if miss:
                improve.append("Your answer is missing STAR parts: " + ", ".join(miss) + ".")
            else:
                good.append("Clear STAR structure.")
        if claims["n_flagged"]:
            improve.append(f"{claims['n_flagged']} statement(s) are not supported by your resume. Remove them or add the real experience to your resume.")
        if claims.get("n_partial"):
            improve.append(f"{claims['n_partial']} statement(s) are only partly supported by your resume. Keep the supported part and drop or verify the rest.")
        if not claims["n_flagged"] and claims["n_personal"] and not claims.get("n_partial"):
            good.append("Every personal claim is backed by your resume.")
        if comp.get("clarity", 1) < 0.6:
            improve.append("Make the answer longer and more specific (aim for 60-150 words).")
        if not re.search(r"\d", " ".join(a for a in [""])) and qtype in ("behavioral", "project") and comp.get("star", 1) < 1:
            improve.append("Quantify the result (for example time saved, accuracy, users).")
        if self.job is not None and comp.get("jd_alignment", 1) < 0.35:
            improve.append("Link your answer to skills the job asks for.")
        return dict(strengths=good, improvements=improve)
