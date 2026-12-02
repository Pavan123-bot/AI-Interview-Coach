import io, logging, pytest
from coach import config
from coach.validation import (ValidationError, validate_upload_name, validate_document, validate_answer, validate_question_count,
                              validate_difficulty, validate_mode, validate_role)
from coach.pipeline import build_context
from coach.text_utils import read_any
from coach.logging_setup import get_logger


def test_unsupported_file_type():
    with pytest.raises(ValidationError):
        read_any(io.BytesIO(b"x"), "resume.exe")
    assert validate_upload_name("cv.PDF") == ".pdf"


@pytest.mark.parametrize("bad", ["", "   ", None, "short"])
def test_empty_documents(bad):
    with pytest.raises(ValidationError):
        validate_document(bad, "resume")


def test_build_context_rejects_empty():
    sample_resume = "Jane Doe\nSkills: Python, SQL, machine learning\nProjects: built a churn model with scikit-learn"
    with pytest.raises(ValidationError):
        build_context("", "x" * 100)
    with pytest.raises(ValidationError):
        build_context(sample_resume, "   ")


def test_empty_answer(ds_ctx):
    with pytest.raises(ValidationError):
        validate_answer("  ")
    q = {"qid": "x", "type": "technical", "skill": "python", "difficulty": "Easy", "question": "What is a list?", "keypoints": "list"}
    with pytest.raises(ValidationError):
        ds_ctx.evaluate(q, "  ", strict=True)


@pytest.mark.parametrize("n", [0, -1, 31, "abc", None])
def test_bad_question_count(n):
    with pytest.raises(ValidationError):
        validate_question_count(n)
    assert validate_question_count("5") == 5


def test_bad_difficulty_mode_role():
    for f, v in ((validate_difficulty, "Impossible"), (validate_mode, "Casual"), (validate_role, "Chef")):
        with pytest.raises(ValidationError):
            f(v)
    assert all(validate_mode(m) == m for m in config.INTERVIEW_MODES)


def test_logging_redacts_secrets(caplog):
    log = get_logger("test")
    from coach.logging_setup import _Redact
    rec = logging.LogRecord("coach.test", logging.INFO, "", 0, "key sk-abcdef123456789 here", None, None)
    _Redact().filter(rec)
    assert "sk-abcdef" not in rec.msg and "[REDACTED]" in rec.msg


def test_backend_status_has_no_secret(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value-123456")
    assert "sk-secret" not in str(config.backend_status())
