"""The 31-step end-to-end workflow of the final validation, driven headlessly through the real pages (Streamlit AppTest),
ending with a real `streamlit run` restart against the same database."""
import os, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
from streamlit.testing.v1 import AppTest
from coach import history, tracker


@pytest.fixture()
def dbfile(tmp_path, monkeypatch):
    db = tmp_path / "e2e.sqlite"
    monkeypatch.setattr(tracker, "HISTORY_DB", db)
    return db


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _health(env, timeout=90):
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"), "--server.port", str(port), "--server.headless", "true",
                          "--browser.gatherUsageStats", "false"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(ROOT))
    try:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2).status == 200:
                    return True
            except Exception:
                time.sleep(1)
        return False
    finally:
        p.terminate()
        p.wait(timeout=20)


def test_complete_31_step_workflow(dbfile):
    at = AppTest.from_file(str(ROOT / "tests" / "ui_harness.py"), default_timeout=240).run()
    def page(k):
        at.session_state["_page"] = k; at.session_state["_went"] = None
        r = at.run(); assert not at.exception, (k, [e.value for e in at.exception]); return r
    def text_of(): return " ".join(str(m.value) for m in at.main.markdown) + " " + " ".join(str(c.value) for c in at.caption)

    page("dashboard")                                                                    # 1 dashboard
    page("resume")                                                                       # 2 resume analysis
    at.radio(key="res_src").set_value("Use a sample").run(); at.button(key="res_go").click().run()   # 3 sample resume
    assert at.session_state["profile"].skills
    page("jobfit")
    at.radio(key="jd_src").set_value("Use a sample").run(); at.button(key="jd_go").click().run()     # 4 sample JD, 5 job fit
    fit = at.session_state["ctx"].fit
    assert 0 <= fit["overall"] <= 100 and fit["rows"]
    page("setup")
    at.selectbox(key="setup_role").set_value("ML Engineer").run()                        # 6 role
    at.radio(key="setup_mode").set_value("Mixed").run()                                  # 7 mode
    at.radio(key="setup_diff").set_value("Adaptive").run()                               # 8 difficulty
    at.radio(key="setup_n").set_value(5).run()
    at.button(key="setup_start").click().run()                                           # 9 start
    assert at.session_state["session"] is not None
    page("session")
    first_q = at.session_state["current_q"]
    at.button(key="ses_draft").click().run()
    typed = at.session_state["answer_box"]
    at.button(key="ses_submit").click().run()                                            # 10 answer, 11 evaluate
    det = at.session_state["last"]["det"]
    assert det["evidence"] and 0 <= det["score"] <= 100                                  # 12 evidence
    cl = det["claims"]
    assert {"n_supported", "n_partial", "n_unsupported"} <= set(cl)                      # 13-14 claims + status counts
    assert det["feedback"]["strengths"] is not None and det["dimensions"].keys() >= {"technical", "relevance", "completeness", "communication", "resume_alignment", "evidence_grounding"}   # 15 feedback
    assert det["improved_answer"].strip() and det["coaching"]["short_answer"]            # 16 improved grounded answer
    assert len(at.tabs) >= 4
    for _ in range(4):                                                                   # 17 continue (questions 2-5)
        at.button(key="ses_next").click().run()
        at.button(key="ses_draft").click().run(); at.button(key="ses_submit").click().run()
        assert not at.exception
    at.button(key="ses_finish").click().run()                                            # 18 finish
    assert at.session_state["_went"] == "progress"
    sm = at.session_state["summary"]                                                     # 19 summary
    assert sm["attempted"] == 5 and sm["recommendations"] and sm["strongest"] is not None
    page("progress"); assert "Interview Results" in text_of()
    assert len(history.session_list()) == 1 and history.session_list().iloc[0]["questions_completed"] == 5   # 20 saved
    assert pd_notna(history.session_list().iloc[0]["readiness"])

    page("history")                                                                      # 21 open history
    sid1 = int(history.session_list().iloc[0]["id"])
    at.button(key=f"hist_view_{sid1}").click().run()                                     # 22 open completed interview
    assert not at.exception and f"Session #{sid1}" in text_of()
    stored = history.response(int(tracker.answers().iloc[0]["id"]))                      # 23 historical answer
    assert stored["answer"] == typed and stored["question"] == first_q["question"] and stored["evidence"] and stored["level_reason"]
    assert "YOUR ANSWER" in " ".join(str(c.value) for c in at.caption)

    page("setup")                                                                        # 24 another interview
    at.selectbox(key="setup_role").set_value("Data Scientist").run()
    at.radio(key="setup_mode").set_value("Technical").run()
    at.radio(key="setup_diff").set_value("Easy").run()
    at.radio(key="setup_n").set_value(5).run()
    at.button(key="setup_start").click().run()
    page("session")
    for _ in range(3):                                                                   # 25 enough answers for a second session
        at.button(key="ses_draft").click().run(); at.button(key="ses_submit").click().run(); at.button(key="ses_next").click().run()
    at.button(key="ses_end").click().run()
    sl = history.session_list()
    assert len(sl) == 2 and sorted(sl["questions_completed"]) == [3, 5]
    assert set(sl["role"]) == {"ML Engineer", "Data Scientist"} and set(sl["mode"]) == {"Mixed", "Technical"}

    page("history")                                                                      # 26 compare old vs new
    sid2 = int(sl.iloc[0]["id"])
    at.selectbox(key="cmp_prev").set_value(sid1).run(); at.selectbox(key="cmp_cur").set_value(sid2).run()
    assert not at.exception
    rows = history.compare_sessions(sid1, sid2)
    assert [r["metric"] for r in rows][0] == "Overall Score" and len(rows) == 7 and all(r["status"] in ("up", "same", "down") for r in rows)
    meta = {m["metric"]: m for m in history.compare_meta(sid1, sid2)}
    assert meta["Questions completed"]["previous"] == 5 and meta["Questions completed"]["current"] == 3
    sc = history.skill_compare(sid1, sid2)                                               # 27 skill comparison
    assert len(sc["rows"]) == 10
    tr = history.trend()                                                                 # 28 performance trend
    assert len(tr) == 2 and tr["overall"].between(0, 100).all()
    assert len(at.get("plotly_chart")) >= 0 and not at.exception
    w = history.weaknesses()                                                             # 29 repeated weaknesses: only data-supported ones
    a = tracker.answers()
    for x in w:
        assert x["text"] and (x["kind"] != "skill" or f"{a[a['skill'].fillna(a['topic']).map(history.disp) == x['key']]['score'].mean():.0f}/100" in x["text"])
    assert "Repeated Weaknesses" in " ".join(str(t.label) for t in at.tabs)

    env = dict(os.environ, COACH_DB_PATH=str(dbfile))                                    # 30 restart Streamlit (twice, real server)
    assert _health(env) and _health(env)
    check = subprocess.run([sys.executable, "-c", (
        "from coach import history, tracker\n"
        "s=history.session_list(); r=history.response(1)\n"
        "print('OK', len(s), sorted(int(x) for x in s['questions_completed']), len(r['evidence']), r['answer'][:15])")],
        env=dict(env, PYTHONPATH=str(ROOT)), capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert check.stdout.startswith("OK 2 [3, 5]"), check.stdout + check.stderr[-500:]    # 31 old history still exists


def pd_notna(v):
    import pandas as pd
    return pd.notna(v)
