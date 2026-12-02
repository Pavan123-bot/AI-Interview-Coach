"""Session state, cached resources and the thin controller that wires UI actions to the existing coach/ backend.
No ML or scoring logic lives here: every number comes from a coach.* call."""
from __future__ import annotations
import functools
import subprocess
import sys
from pathlib import Path
import streamlit as st
from coach import analytics, tracker, config, report
from coach.logging_setup import get_logger
from coach.pipeline import build_context, load_question_bank
from coach.recommender import readiness
from coach.resume_parser import parse_resume
from coach.roles import target_role_for_job
from coach.validation import (ValidationError, validate_difficulty, validate_mode, validate_question_count, validate_role)

log = get_logger("ui")
S = st.session_state
ROOT = Path(__file__).resolve().parents[2]
QUESTION_COUNTS = [5, 10, 15, 20]
DIFFICULTY_CHOICES = config.DIFFICULTY_LEVELS + ["Adaptive"]
MODE_HELP = {"Technical": "Test your knowledge of programming, ML, data science and AI.",
             "HR": "Practise motivation, career goals, strengths and culture-fit questions.",
             "Behavioral": "Answer 'tell me about a time...' questions using the STAR structure.",
             "Project": "Explain the projects on your resume: decisions, results and trade-offs.",
             "Scenario": "Test how you would respond to realistic workplace situations.",
             "Mixed": "A balanced rotation of technical, scenario, project and behavioural questions."}


# ---------------------------------------------------------------- cached resources
class ModelsUnavailable(ValidationError):
    """The trained models are missing and could not be rebuilt."""


@st.cache_resource(show_spinner="Loading models (first run trains them, about 2 minutes)...")
def bootstrap():
    if not (config.MODEL_DIR / "question_classifier.joblib").exists():
        log.info("models missing: training")
        try:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "train_all.py")], check=True)
        except Exception as e:
            log.exception("training failed")
            raise ModelsUnavailable("The trained models are missing and could not be rebuilt automatically. Run `python scripts/train_all.py` once in a terminal, then reload this page.") from e
    from coach.classifiers import predict_question_type, predict_resume_category
    log.info("models ready")
    return predict_question_type, predict_resume_category


@st.cache_resource
def bank():
    return load_question_bank()


def predictors():
    return bootstrap()


# ---------------------------------------------------------------- accessors
def ctx():
    return S.get("ctx")


def profile():
    return S.get("profile") or (S["ctx"].profile if "ctx" in S else None)


def cfg() -> dict:
    return S.setdefault("cfg", dict(role=config.TARGET_ROLES[0], mode="Mixed", difficulty="Adaptive", n_questions=10))


def run_cfg() -> dict:
    """The configuration the running interview was started with (changing the setup page does not alter a running interview)."""
    return S.get("run_cfg") or cfg()


def session():
    return S.get("session")


def current_difficulty() -> str | None:
    if session():
        return session().level_name
    o = analytics.overview()
    return o["last_difficulty"] if o else None


def current_readiness() -> float | None:
    sess = session()
    if sess and sess.history and ctx():
        return readiness(sess.history, ctx().fit, sess.mastery_table())["score"]
    o = analytics.overview()
    return o["last_readiness"] if o else None


def target_role_label() -> str | None:
    if "cfg" in S:
        return S["cfg"]["role"]
    return target_role_for_job(ctx().job.title, ctx().job.role_family) if ctx() else None


# ---------------------------------------------------------------- resume / job actions
def _rebuild() -> None:
    if S.get("resume_text") and S.get("jd_text"):
        S["ctx"] = build_context(S["resume_text"], S["jd_text"], S.get("resume_pages"))
        for k in ("session", "sid", "current_q", "last"):
            S.pop(k, None)


def set_resume(text: str, pages: list[str] | None, filename: str) -> None:
    """Parse the resume (validated); rebuild the full context if a job description is already present."""
    from coach.validation import validate_document
    text = validate_document(text, "resume")
    S["profile"] = parse_resume(text, pages=pages)
    S.update(resume_text=text, resume_pages=pages, resume_name=filename)
    _rebuild()
    log.info("resume set: %s", filename)


def set_job(text: str) -> None:
    from coach.validation import validate_document
    S["jd_text"] = validate_document(text, "job description")
    if not S.get("resume_text"):
        raise ValidationError("Upload your resume first (Resume Analysis page), then analyse the job description.")
    _rebuild()
    S["cfg_from_job"] = target_role_for_job(S["ctx"].job.title, S["ctx"].job.role_family)


# ---------------------------------------------------------------- interview controller
def start_interview() -> None:
    c = cfg()
    validate_role(c["role"]); validate_mode(c["mode"]); n = validate_question_count(c["n_questions"])
    if c["difficulty"] != "Adaptive":
        validate_difficulty(c["difficulty"])
    if not ctx():
        raise ValidationError("Add your resume and a job description first.")
    fixed = c["difficulty"] != "Adaptive"
    S["session"] = ctx().new_session(bank(), seed=len(tracker.sessions()), mode=c["mode"], role=c["role"], difficulty=c["difficulty"] if fixed else None, lock_difficulty=fixed)
    S["sid"] = tracker.new_session(ctx().profile.name, ctx().job.title, ctx().fit["overall"], config=dict(c, n_questions=n))
    S["run_cfg"] = dict(c, n_questions=n)
    S["skipped"], S["answer_ids"], S["finished"] = 0, [], None
    S["current_q"] = S["session"].next_question()
    for k in ("last", "answer_box", "suggest_meta", "voice_box", "voice_info"):
        S.pop(k, None)
    S["audio_n"] = S.get("audio_n", 0) + 1          # new key => the recorder widget starts empty for the next question
    log.info("interview started: %s", c)


def question_number() -> int:
    return len(session().history) + S.get("skipped", 0) + 1


def is_complete() -> bool:
    return question_number() > run_cfg()["n_questions"] or S.get("current_q") is None


def submit_answer(answer: str, via: str = "text") -> None:
    """Evaluate (backend), record in the adaptive engine, persist; the result is kept for the feedback panel."""
    from coach.validation import validate_answer
    answer = validate_answer(answer)
    q = S["current_q"]
    det = ctx().evaluate_full(q, answer)       # the single evaluation path: typed and spoken answers both end up here
    det["input_mode"] = via
    sess = session()
    rec = sess.record(q, det["score"], flagged=det["claims"]["n_unsupported"], components=det["components"], missed=[k["point"] for k in det["keypoints"] if not k["hit"]])
    rc = run_cfg()
    avg3 = sum(h["score"] for h in sess.history[-3:]) / len(sess.history[-3:])
    if sess.lock_level:
        why = f"Difficulty is fixed at {rec['level_after']} by your interview setup."
    elif rec["level_after"] == rec["level_before"]:
        why = f"Difficulty stayed at {rec['level_after']}: this answer scored {det['score']:.0f}/100 (average of last answers {avg3:.0f})."
    else:
        why = f"Difficulty changed from {rec['level_before']} to {rec['level_after']}: this answer scored {det['score']:.0f}/100 (average of last answers {avg3:.0f})."
    aid = tracker.log_answer(S["sid"], rec, detail=det, context=dict(role=rc["role"], mode=rc["mode"], level_reason=why))
    S["answer_ids"].append(aid)
    S["eval_answer_id"] = aid
    S["last"] = dict(det=det, rec=rec, answer_id=aid)


def next_question(skip: bool = False) -> None:
    sess = session()
    if skip and S.get("current_q"):
        sess.asked.append(S["current_q"]["qid"])   # not asked again
        S["skipped"] = S.get("skipped", 0) + 1
    S["current_q"] = None if question_number() > run_cfg()["n_questions"] else sess.next_question()
    for k in ("last", "answer_box", "suggest_meta", "voice_box", "voice_info", "voice_error"):
        S.pop(k, None)
    S["audio_n"] = S.get("audio_n", 0) + 1


def end_interview() -> None:
    """Save readiness, clear the live session and send the user to Progress & Analytics."""
    sess = session()
    if sess is not None and sess.history and ctx():
        rd = readiness(sess.history, ctx().fit, sess.mastery_table())
        tracker.close_session(S["sid"], rd["score"])
        S["finished"] = rd
        S["summary"] = report.interview_summary(S["sid"], skipped=S.get("skipped", 0))
        S["summary_meta"] = dict(candidate=ctx().profile.name, role=target_role_label() or "")
    for k in ("session", "current_q", "last", "answer_box", "suggest_meta", "voice_box", "voice_info", "voice_error"):
        S.pop(k, None)
    S["_goto"] = "progress"


def transcribe_recording(wav_bytes: bytes) -> None:
    """Speech-to-text for a recorded answer; the transcript goes into the editable voice box.  Errors are shown, never raised."""
    from coach import speech
    S.pop("voice_error", None)
    try:
        t = speech.transcribe(wav_bytes)
        S["voice_box"] = t.text
        S["voice_info"] = dict(backend=t.backend, seconds=t.seconds, elapsed=t.elapsed)
    except speech.SpeechError as e:
        S["voice_error"] = str(e)
    except Exception:
        log.exception("transcription failed")
        S["voice_error"] = "Speech recognition failed unexpectedly. You can record again, or type your answer."


def suggest_into_box() -> None:
    ga = ctx().suggest_answer(S["current_q"])
    S["answer_box"] = ga.text
    S["suggest_meta"] = dict(mode=ga.mode, gaps=list(ga.gaps), used=len(ga.used_evidence))


def practice_question(q: dict) -> None:
    """Start a short session whose first question is one chosen in the Question Bank."""
    mode = {"technical": "Technical", "hr": "HR", "behavioral": "Behavioral", "project": "Project", "scenario": "Scenario"}[q["type"]]
    c = cfg(); c.update(mode=mode, difficulty=q["difficulty"], n_questions=5)
    S["setup_mode"], S["setup_diff"], S["setup_n"] = mode, q["difficulty"], 5
    start_interview()
    S["current_q"] = q
    session().last_reason = "You chose this question from the Question Bank to practise it."


# ---------------------------------------------------------------- error handling
def safe_page(fn):
    """Show a friendly message instead of a Python traceback; the technical error goes to the log."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except ValidationError as e:
            st.error(str(e), icon="⚠️")
        except Exception:
            log.exception("page %s failed", fn.__module__)
            st.error("Something went wrong while loading this page. Your data is safe; please go back and try again, or upload your resume again.", icon="⚠️")
    return wrapper
