"""Input validation, graceful failure, and the status of optional components (NLI, SBERT, LLM).
LLM tests use a MOCKED generator: they check fallback and claim-checking behaviour, not real LLM output quality."""
import io, os, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
from coach import answer_generator, claim_detector, config, embeddings, tracker, validation
from coach.validation import ValidationError
from coach.pipeline import build_context, load_question_bank
from coach.text_utils import read_any

RESUME = (ROOT / "sample" / "sample_resume_data_scientist.txt").read_text()
JD = (ROOT / "sample" / "sample_job_data_scientist.txt").read_text()


@pytest.fixture(scope="module")
def ctx():
    return build_context(RESUME, JD)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("text,kind,msg", [("", "resume", "empty"), ("   \n ", "job description", "empty"), ("hi", "resume", "too short"),
                                           ("x" * (config.MAX_TEXT_CHARS + 1), "resume", "too long")])
def test_document_validation(text, kind, msg):
    with pytest.raises(ValidationError, match=msg):
        validation.validate_document(text, kind)


def test_invalid_file_type_and_oversized_upload(monkeypatch):
    with pytest.raises(ValidationError, match="Unsupported file type"):
        read_any(io.BytesIO(b"abc"), "resume.exe")
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0.001)
    with pytest.raises(ValidationError, match="too large"):
        read_any(io.BytesIO(b"a" * 5000), "resume.txt")


def test_answer_validation():
    for bad, msg in (("", "empty"), ("   ", "empty"), ("a" * (config.MAX_ANSWER_CHARS + 1), "too long")):
        with pytest.raises(ValidationError, match=msg):
            validation.validate_answer(bad)
    assert validation.validate_answer("  ok  ") == "ok"


@pytest.mark.parametrize("fn,val", [(validation.validate_role, "Astronaut"), (validation.validate_mode, "Chaos"), (validation.validate_difficulty, "Impossible"),
                                    (validation.validate_question_count, 0), (validation.validate_question_count, "abc"), (validation.validate_question_count, 999)])
def test_invalid_selections_rejected(fn, val):
    with pytest.raises(ValidationError):
        fn(val)


def test_missing_database_is_created_and_empty(tmp_path):
    db = tmp_path / "does" / "not" / "exist" / "h.sqlite"
    from coach import history
    assert tracker.sessions(db).empty and history.session_list(db).empty and history.weaknesses(db) == [] and history.trend(db).empty
    assert db.exists()


def test_missing_models_give_friendly_error(monkeypatch, tmp_path):
    from ui import state
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "no_models")
    monkeypatch.setattr(state.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("training failed")))
    with pytest.raises(state.ModelsUnavailable, match="train_all.py"):
        state.bootstrap.__wrapped__()


def test_clear_history_removes_everything_and_works_twice(tmp_path):
    db = tmp_path / "h.sqlite"
    sid = tracker.new_session("T", "J", 1.0, path=db)
    tracker.clear_history(db)
    assert tracker.sessions(db).empty and tracker.answers(db).empty
    tracker.clear_history(db)


def test_ui_shows_friendly_error_for_short_resume_and_empty_answer():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "tests" / "ui_harness.py"), default_timeout=120).run()
    at.session_state["_page"] = "resume"; at.run()
    at.radio(key="res_src").set_value("Paste text").run()
    at.text_area(key="res_paste").set_value("tiny resume").run()
    at.button(key="res_go").click().run()
    assert not at.exception and any("too short" in e.value for e in at.error)


# ---------------------------------------------------------------- optional components: status checks
def test_no_api_key_means_offline_extractive_generation(monkeypatch, ctx):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    q = load_question_bank().iloc[0].to_dict()
    ga = ctx.suggest_answer(q)
    assert ga.mode != "llm" and ga.text


def test_llm_failure_falls_back_to_extractive(monkeypatch, ctx):
    monkeypatch.setattr(answer_generator, "_llm_answer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no network")))
    q = load_question_bank().iloc[0].to_dict()
    ga = answer_generator.generate_answer(q, ctx.profile, ctx.job, ctx.retriever, ctx.fit, use_llm=True)
    assert ga.mode != "llm" and ga.text


def test_mocked_llm_output_is_still_claim_checked(monkeypatch, ctx):
    """MOCKED: a fake 'LLM' invents a Google job; the claim detector must flag it.  This does not evaluate a real LLM."""
    fake = answer_generator.GeneratedAnswer("I led a team of 40 engineers at Google and shipped a billion-user model.", "llm", [], [])
    monkeypatch.setattr(answer_generator, "_llm_answer", lambda *a, **k: fake)
    q = load_question_bank().iloc[0].to_dict()
    ga = answer_generator.generate_answer(q, ctx.profile, ctx.job, ctx.retriever, ctx.fit, use_llm=True)
    assert ga.mode == "llm"
    res = ctx.detector.check_answer(ga.text)
    assert res["n_flagged"] + res["n_partial"] >= 1


def test_nli_requested_but_unavailable_degrades_gracefully(monkeypatch, ctx):
    monkeypatch.setenv("COACH_NLI", "1")
    monkeypatch.setattr(claim_detector, "_NLI", {"pipe": None, "tried": False})
    try:
        import transformers  # noqa: F401
        pytest.skip("transformers installed: NLI would really run")
    except ImportError:
        pass
    assert claim_detector._nli_entail("a premise", "a hypothesis") is None
    assert ctx.detector.check_answer("I built churn models in Python.")["n_personal"] >= 1     # detector still works without NLI


def test_sbert_requested_but_unavailable_falls_back_to_lsa(monkeypatch):
    try:
        import sentence_transformers  # noqa: F401
        pytest.skip("sentence-transformers installed")
    except ImportError:
        pass
    monkeypatch.setenv("COACH_EMBEDDER", "sbert")
    monkeypatch.setattr(embeddings, "_CACHE", {})
    assert isinstance(embeddings.get_embedder(), embeddings.LSAEmbedder)


def test_voice_recording_is_not_written_to_disk(tmp_path, monkeypatch):
    import tempfile
    from coach import speech
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = {p.name for p in tmp_path.rglob("*")}
    try:
        speech.transcribe((ROOT / "tests" / "data" / "speech_sample.wav").read_bytes())
    except speech.SpeechError:
        pass
    assert {p.name for p in tmp_path.rglob("*")} == before
