"""Headless UI tests: every page renders without an exception, and the core flow (resume -> job -> setup -> session -> answer -> next -> end) works."""
import os, sys, tempfile
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
from streamlit.testing.v1 import AppTest
from coach import config

ENTRY = str(ROOT / "tests" / "ui_harness.py")
PAGES = ["dashboard", "resume", "jobfit", "setup", "session", "evaluation", "mastery", "progress", "history", "bank", "models", "settings"]


def _app():
    at = AppTest.from_file(ENTRY, default_timeout=180)
    return at


def _goto(at, key):
    at.session_state["_page"] = key
    at.session_state["_went"] = None
    return at.run()


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch, tmp_path):
    from coach import tracker
    monkeypatch.setattr(tracker, "HISTORY_DB", tmp_path / "h.sqlite")


@pytest.mark.parametrize("key", PAGES)
def test_page_renders_empty(key):
    at = _app().run()
    at = _goto(at, key)
    assert not at.exception, [e.value for e in at.exception]


def test_theme_sync():
    from ui import theme
    txt = (ROOT / ".streamlit" / "config.toml").read_text()
    assert theme.PRIMARY.lower() in txt.lower()


def _by_key(at, kind, key):
    return next(w for w in getattr(at, kind) if w.key == key)


def test_full_flow():
    at = _app().run()
    at = _goto(at, "resume")
    at.radio(key="res_src").set_value("Use a sample").run()
    at.button(key="res_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["profile"] is not None
    at = _goto(at, "jobfit")
    at.radio(key="jd_src").set_value("Use a sample").run()
    at.button(key="jd_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["ctx"].fit
    at = _goto(at, "setup")
    at.radio(key="setup_n").set_value(5).run()
    at.button(key="setup_start").click().run()
    assert not at.exception, [e.value for e in at.exception]
    at = _goto(at, "session")
    assert not at.exception
    first = at.session_state["current_q"]["qid"]
    for i in range(2):
        at.button(key="ses_draft").click().run()
        assert at.session_state["answer_box"].strip()
        at.button(key="ses_submit").click().run()
        assert not at.exception, [e.value for e in at.exception]
        assert at.session_state["last"]["det"]["score"] is not None
        assert len(at.tabs) >= 4
        at.button(key="ses_next").click().run()
        assert not at.exception
    assert at.session_state["current_q"]["qid"] != first
    # skip then end -> progress page
    at.button(key="ses_skip").click().run()
    at.button(key="ses_end").click().run()
    assert not at.exception, [e.value for e in at.exception]
    for key in ("evaluation", "mastery", "progress", "dashboard", "bank"):
        at = _goto(at, key)
        assert not at.exception, (key, [e.value for e in at.exception])
    from coach import tracker
    assert len(tracker.answers()) == 2
    at = _goto(at, "bank")
    at.button(key=next(b.key for b in at.button if b.key and b.key.startswith("qb_p_"))).click().run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page,key,target", [("dashboard", "dash_start", "setup"), ("dashboard", "dash_resume", "resume"), ("dashboard", "dash_fit", "jobfit"),
                                             ("dashboard", "dash_progress", "progress"), ("session", "ses_to_resume", "resume"), ("evaluation", "ev_to_setup", "setup"),
                                             ("progress", "pa_start", "setup"), ("mastery", "sm_start", "setup"), ("jobfit", "fit_to_resume", "resume")])
def test_nav_buttons(page, key, target):
    at = _goto(_app().run(), page)
    at.button(key=key).click().run()
    assert not at.exception
    assert at.session_state["_went"] == target


def test_sidebar_start_button():
    at = _app().run()
    at.button(key="sb_start").click().run()
    assert at.session_state["_went"] == "setup"


@pytest.mark.parametrize("key", PAGES)
def test_pages_not_blank(key):
    at = _goto(_app().run(), key)
    assert len(at.main) > 2, key


def test_end_interview_goes_to_progress():
    at = _app().run()
    at = _goto(at, "resume"); at.radio(key="res_src").set_value("Use a sample").run(); at.button(key="res_go").click().run()
    at = _goto(at, "jobfit"); at.radio(key="jd_src").set_value("Use a sample").run(); at.button(key="jd_go").click().run()
    at = _goto(at, "setup"); at.button(key="setup_start").click().run()
    at = _goto(at, "session"); at.button(key="ses_end").click().run()
    assert at.session_state["_went"] == "progress"
    assert not at.exception


def _start_session(at):
    at = _goto(at, "resume"); at.radio(key="res_src").set_value("Use a sample").run(); at.button(key="res_go").click().run()
    at = _goto(at, "jobfit"); at.radio(key="jd_src").set_value("Use a sample").run(); at.button(key="jd_go").click().run()
    at = _goto(at, "setup"); at.radio(key="setup_n").set_value(5).run(); at.button(key="setup_start").click().run()
    return _goto(at, "session")


def test_voice_transcribe_edit_submit_uses_same_backend():
    """Recording -> transcription (state controller) -> edited text -> the same evaluate_full path as typed answers."""
    wav = (ROOT / "tests" / "data" / "speech_sample.wav").read_bytes()
    at = _start_session(_app().run())
    assert at.get("audio_input"), "voice recorder missing"
    # transcription step (what the 'Transcribe recording' button runs)
    at.session_state["voice_error"] = None
    from coach import speech
    t = speech.transcribe(wav)
    assert t.text.strip()
    # user edits the transcription, then submits as voice
    at.session_state["voice_box"] = "A decision tree splits the data using features to reduce impurity, and a random forest averages many trees to reduce variance."
    at.session_state["voice_info"] = dict(backend=t.backend, seconds=t.seconds, elapsed=t.elapsed)
    at.run()
    at.button(key="ses_submit_voice").click().run()
    assert not at.exception, [e.value for e in at.exception]
    last = at.session_state["last"]["det"]
    assert last["input_mode"] == "voice" and last["coaching"]["short_answer"] and last["score"] > 0
    assert len(at.tabs) >= 4


def test_voice_error_shows_and_typing_still_works():
    at = _start_session(_app().run())
    at.session_state["voice_error"] = "No speech was recognised."
    at.run()
    assert any("No speech" in e.value for e in at.error)
    at.button(key="ses_draft").click().run()
    at.button(key="ses_submit").click().run()
    assert not at.exception and at.session_state["last"]["det"]["input_mode"] == "text"


def test_empty_voice_submission_rejected():
    at = _start_session(_app().run())
    at.session_state["voice_box"] = "   "
    at.run()
    at.button(key="ses_submit_voice").click().run()
    assert "last" not in at.session_state or at.session_state["last"] is None


def test_summary_after_ending_interview():
    at = _start_session(_app().run())
    for _ in range(2):
        at.button(key="ses_draft").click().run(); at.button(key="ses_submit").click().run(); at.button(key="ses_next").click().run()
    at.button(key="ses_end").click().run()
    assert at.session_state["_went"] == "progress"
    sm = at.session_state["summary"]
    assert sm["attempted"] == 2 and sm["recommendations"]
    at = _goto(at, "progress")
    assert not at.exception, [e.value for e in at.exception]
    assert any("Interview Results" in m.value for m in at.markdown) or any("Interview Results" in (m.value or "") for m in at.main.markdown)


def test_transcribe_controller_fills_editable_box_or_error():
    wav = (ROOT / "tests" / "data" / "speech_sample.wav").read_bytes()
    src = f'''
import sys
sys.path[:0] = [r"{ROOT}", r"{ROOT / 'app'}"]
import streamlit as st
from ui import state
state.transcribe_recording(st.session_state["wav"])
'''
    at = AppTest.from_string(src, default_timeout=60)
    at.session_state["wav"] = wav
    at.run()
    assert not at.exception
    assert at.session_state["voice_box"].strip() and at.session_state["voice_info"]["seconds"] > 1
    at2 = AppTest.from_string(src, default_timeout=60)
    at2.session_state["wav"] = b""
    at2.run()
    assert not at2.exception and "No audio" in at2.session_state["voice_error"] and "voice_box" not in at2.session_state


def _run_interview(at, n=2, end=True):
    at = _goto(at, "setup"); at.radio(key="setup_n").set_value(5).run(); at.button(key="setup_start").click().run()
    at = _goto(at, "session")
    for _ in range(n):
        at.button(key="ses_draft").click().run(); at.button(key="ses_submit").click().run(); at.button(key="ses_next").click().run()
    if end:
        at.button(key="ses_end").click().run()
    return at


def test_history_empty_state():
    at = _goto(_app().run(), "history")
    assert any("No previous interviews yet. Complete your first interview to build your history." in (e.value or "") for e in at.markdown) or \
        "No previous interviews yet" in str([m.value for m in at.main.markdown])


def test_end_to_end_two_interviews_history_compare_trend():
    from coach import history, tracker
    at = _app().run()
    at = _goto(at, "resume"); at.radio(key="res_src").set_value("Use a sample").run(); at.button(key="res_go").click().run()
    at = _goto(at, "jobfit"); at.radio(key="jd_src").set_value("Use a sample").run(); at.button(key="jd_go").click().run()
    at = _run_interview(at, n=2)
    at = _run_interview(at, n=3)
    sl = history.session_list()
    assert len(sl) == 2 and sorted(sl["questions_completed"]) == [2, 3]
    # one saved response has everything the spec lists
    r = history.response(int(tracker.answers().iloc[0]["id"]))
    assert r["evidence"] and r["claims"] is not None and r["level_reason"] and r["role"] and r["mode"] and r["s_overall"] is not None
    at = _goto(at, "history")
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) >= 5
    sid = int(sl.iloc[0]["id"])
    at.button(key=f"hist_view_{sid}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Session #%d" % sid in (m.value or "") for m in at.markdown)
    assert any("YOUR ANSWER" in (c.value or "") for c in at.caption)
    # comparison tab renders with two real sessions
    assert at.selectbox(key="cmp_prev").value != at.selectbox(key="cmp_cur").value
    assert any("Overall Score: Previous" in str(x) for x in at.main.markdown) or len(at.dataframe) >= 1
    # other pages still render with real history
    for key in ("dashboard", "progress", "evaluation", "settings"):
        at = _goto(at, key)
        assert not at.exception, (key, [e.value for e in at.exception])
    at = _goto(at, "dashboard")
    assert any("Progress Since Last Interview" in (m.value or "") for m in at.markdown)


def test_historical_answer_view_is_read_only():
    from coach import tracker
    import sqlite3
    at = _app().run()
    at = _goto(at, "resume"); at.radio(key="res_src").set_value("Use a sample").run(); at.button(key="res_go").click().run()
    at = _goto(at, "jobfit"); at.radio(key="jd_src").set_value("Use a sample").run(); at.button(key="jd_go").click().run()
    at = _run_interview(at, n=1)
    def dump():
        c = sqlite3.connect(tracker.HISTORY_DB)
        try:
            return [list(c.execute(f"SELECT * FROM {t}")) for t in ("sessions", "answers", "evidence", "claims")]
        finally:
            c.close()
    before = dump()
    at = _goto(at, "evaluation")
    assert not at.exception and at.selectbox(key="ev_pick")
    assert dump() == before
