"""Voice answering, answer coaching, interview summary and PDF report."""
import io, sys, wave
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
from coach import speech, coaching, tracker, report
from coach.pipeline import build_context, load_question_bank

WAV = (ROOT / "tests" / "data" / "speech_sample.wav").read_bytes()
RESUME = (ROOT / "sample" / "sample_resume_data_scientist.txt").read_text()
JD = (ROOT / "sample" / "sample_job_data_scientist.txt").read_text()


@pytest.fixture(scope="module")
def ctx():
    return build_context(RESUME, JD)


def _wav(samples, sr=16000):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(np.asarray(samples, "<i2").tobytes())
    return b.getvalue()


# ---------------------------------------------------------------- speech
def test_transcribe_real_audio_returns_text():
    if not speech.available_backends()["sphinx"][0]:
        pytest.skip("no offline recogniser installed")
    t = speech.transcribe(WAV)
    assert t.text.strip() and t.seconds > 1 and t.backend in ("whisper", "sphinx")


@pytest.mark.parametrize("data,msg", [(b"", "No audio"), (b"x" * 100, "could not be read"), (_wav(np.zeros(4000)), "too short"), (_wav(np.zeros(32000)), "silent")])
def test_speech_errors_are_friendly(data, msg):
    with pytest.raises(speech.SpeechError, match=msg):
        speech.transcribe(data)


def test_resample_and_stereo():
    x, sr = speech.decode_wav(_wav(np.random.randint(-3000, 3000, 44100), sr=44100))
    assert sr == 16000 and abs(len(x) - 16000) < 5


def test_backend_failure_falls_back_to_error(monkeypatch):
    monkeypatch.setattr(speech, "available_backends", lambda: {"whisper": (False, ""), "sphinx": (True, ""), "google": (False, "")})
    monkeypatch.setattr(speech, "_sr_recognize", lambda s, how: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(speech.SpeechError, match="failed"):
        speech.transcribe(WAV)


def test_no_engine_installed_message(monkeypatch):
    monkeypatch.setattr(speech, "available_backends", lambda: {"whisper": (False, ""), "sphinx": (False, ""), "google": (False, "")})
    with pytest.raises(speech.SpeechError, match="pip install"):
        speech.transcribe(WAV)


def test_empty_recognition_message(monkeypatch):
    monkeypatch.setattr(speech, "_sr_recognize", lambda s, how: "")
    monkeypatch.setattr(speech, "_FAILED", {"whisper"})
    with pytest.raises(speech.SpeechError, match="No speech"):
        speech.transcribe(WAV)


# ---------------------------------------------------------------- coaching
def _q(qid="Q001"):
    b = load_question_bank()
    return b[b.qid == qid].iloc[0].to_dict()


def test_reference_answers_cover_every_technical_question():
    b = load_question_bank()
    missing = [q for q in b[b.type == "technical"].qid if q not in coaching._references()]
    assert not missing


def test_full_evaluation_has_coaching(ctx):
    d = ctx.evaluate_full(_q(), "A list is mutable but a tuple is immutable, and tuples are hashable so they can be dictionary keys.")
    co = d["coaching"]
    assert co["has_reference"] and co["short_answer"] and co["follow_up"] and co["remember"]
    assert "immutable" in d["improved_answer"].lower()
    assert set(("mistakes", "incorrect_statements", "missing_concepts")) <= set(co)


def test_poor_answer_gets_mistakes_and_missing_concepts(ctx):
    d = ctx.evaluate_full(_q(), "I like snakes and the weather is nice today in the city.")
    assert d["score"] < 40
    assert d["coaching"]["missing_concepts"] and d["coaching"]["mistakes"]
    assert d["coaching"]["follow_up"].startswith("You did not mention")


def test_fabricated_claim_listed_as_incorrect(ctx):
    d = ctx.evaluate_full(_q("Q005"), "I led a team of 40 engineers at Google where I trained supervised models on labelled data.")
    assert d["claims"]["n_unsupported"] + d["claims"]["n_partial"] >= 1
    assert any("resume" in m for m in d["coaching"]["incorrect_statements"])


def test_contradiction_heuristic():
    out = coaching.possible_contradictions("Tuples are not immutable, they can change.", ["mutable vs immutable", "tuples hashable"])
    assert coaching.possible_contradictions("A tuple is immutable.", ["mutable vs immutable"]) == []
    assert isinstance(out, list)


def test_non_technical_uses_resume_not_reference(ctx):
    d = ctx.evaluate_full(_q("Q066"), "I am a data scientist who built churn models and I want this role to grow.")
    assert not d["coaching"]["has_reference"] and d["coaching"]["short_answer"]


# ---------------------------------------------------------------- summary + PDF
def test_summary_and_pdf(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    sess = ctx.new_session(load_question_bank(), seed=1, mode="Technical")
    sid = tracker.new_session("T", "J", 50.0, path=db)
    for i in range(3):
        q = sess.next_question()
        det = ctx.evaluate_full(q, "A decision tree splits data on features to reduce impurity and a forest averages trees to reduce variance." if i else "no idea")
        rec = sess.record(q, det["score"], flagged=det["claims"]["n_unsupported"], components=det["components"], missed=[k["point"] for k in det["keypoints"] if not k["hit"]])
        tracker.log_answer(sid, rec, path=db, detail=det)
    sm = report.interview_summary(sid, skipped=1, path=db)
    assert sm["attempted"] == 3 and sm["skipped"] == 1 and 0 <= sm["avg_score"] <= 100
    assert sm["weakest"] and sm["recommendations"] and len(sm["answers"]) == 3
    pdf = report.build_pdf(sm, "Test User", "Data Scientist", 55.0)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 1500
    assert report.interview_summary(999, path=db) is None
