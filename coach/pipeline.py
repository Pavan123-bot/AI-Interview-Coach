"""One-call pipeline shared by the Streamlit app, scripts and tests."""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from .resume_parser import parse_resume, CandidateProfile
from .job_parser import parse_job, JobProfile
from .jobfit import score_fit
from .retriever import EvidenceRetriever
from .claim_detector import ClaimDetector
from .coaching import build_coaching, with_reference
from .answer_evaluator import AnswerEvaluator
from .answer_generator import generate_answer
from .adaptive import AdaptiveSession, LEVEL_IDX
from .data_loader import load_all
from .config import DATA_DIR
from .validation import validate_document, validate_answer, validate_mode, validate_role, validate_difficulty
from .logging_setup import get_logger

log = get_logger("pipeline")


@dataclass
class Context:
    profile: CandidateProfile
    job: JobProfile
    fit: dict
    retriever: EvidenceRetriever
    detector: ClaimDetector
    evaluator: AnswerEvaluator

    def new_session(self, bank: pd.DataFrame, seed: int = 0, mode: str = "Mixed", role: str | None = None, difficulty: str | None = None, lock_difficulty: bool = False) -> AdaptiveSession:
        validate_mode(mode)
        if role:
            validate_role(role)
        start = LEVEL_IDX[validate_difficulty(difficulty)] if difficulty else (2 if self.profile.years_experience >= 3 else 1)
        log.info("new session: mode=%s role=%s start_level=%s", mode, role, start)
        return AdaptiveSession(bank=bank, job_weights=self.job.all_weights, candidate_skills=self.profile.skills, start_level=start, seed=seed, mode=mode, role=role, lock_level=lock_difficulty and difficulty is not None)

    def suggest_answer(self, question: dict):
        question = with_reference(question)
        return generate_answer(question, self.profile, self.job, self.retriever, self.fit)

    def evaluate_full(self, question: dict, answer: str) -> dict:
        """evaluate + retrieved evidence + grounded improved answer, serialisable (used by the UI and stored in the database)."""
        return _full_evaluation(self, question, answer)

    def evaluate(self, question: dict, answer: str, strict: bool = False):
        """strict=True (used by the UI on submit) rejects empty answers; strict=False scores them as 0."""
        if strict:
            answer = validate_answer(answer)
        res = self.evaluator.evaluate(question, answer)
        log.info("evaluated answer: type=%s score=%s flagged=%s", question.get("type"), res.get("score"), res["claims"]["n_flagged"])
        return res


def _full_evaluation(ctx: "Context", question: dict, answer: str) -> dict:
    """Everything the UI shows for one answered question, as plain JSON-serialisable data (also what is stored in the database)."""
    question = with_reference(question)
    res = ctx.evaluate(question, answer, strict=True)
    ga = ctx.suggest_answer(question)                      # grounded improved answer + the evidence it was built from
    cl = res["claims"]
    return dict(question=question["question"], qid=question.get("qid"), type=question["type"], skill=question.get("skill"), difficulty=question["difficulty"],
                answer=answer.strip(), score=res["score"], penalty=res["penalty"], dimensions=res["dimensions"], components=res["components"],
                feedback=res["feedback"], star=res["star"], keypoints=[dict(point=k, hit=bool(h), coverage=round(float(f), 2)) for k, h, f in res["keypoints"]],
                claims=dict(n_personal=cl["n_personal"], n_supported=cl["n_supported"], n_partial=cl["n_partial"], n_unsupported=cl["n_flagged"],
                            evidence_coverage=cl["evidence_coverage"], items=[r.to_dict() for r in cl["results"]]),
                evidence=ga.evidence, improved_answer=ga.text, improved_meta=dict(mode=ga.mode, gaps=list(ga.gaps), used=list(ga.used_evidence)),
                coaching=build_coaching(question, answer, res, ga))


def build_context(resume_text: str, jd_text: str, resume_pages: list[str] | None = None) -> Context:
    resume_text = validate_document(resume_text, "resume")
    jd_text = validate_document(jd_text, "job description")
    profile = parse_resume(resume_text, pages=resume_pages)
    log.info("resume parsed: %d chars, %d skills, %d evidence units", len(resume_text), len(profile.skills), len(profile.evidence))
    job = parse_job(jd_text)
    log.info("JD parsed: %d chars, %d required skills", len(jd_text), len(job.required))
    fit = score_fit(profile, job)
    log.info("job fit computed: %s", fit.get("overall"))
    retr = EvidenceRetriever(profile)
    det = ClaimDetector(profile, retr)
    return Context(profile, job, fit, retr, det, AnswerEvaluator(profile, job, det))


def load_question_bank() -> pd.DataFrame:
    p = DATA_DIR / "questions.csv"
    if p.exists():
        return pd.read_csv(p)
    return load_all()["questions"]
