"""Answer Evaluation: review any stored answer in full, or try the Answer Lab (custom question / claim check)."""
from __future__ import annotations
import streamlit as st
from coach import analytics, tracker
from ui import state, theme
from ui.cards import claim_card, coaching_panel, dimension_cards, evidence_card, feedback_panel, question_card
from ui.components import badge_html, empty_state, fmt100, page_header, section
from ui.navigation import nav_button

S = st.session_state


def _current() -> None:
    last = S.get("last")
    if not last:
        with st.container(border=True):
            empty_state("No current answer", "Submit an answer in the Interview Session and its full evaluation appears here. Earlier answers are under Historical Answers.", "📋")
        nav_button("Go to Interview Session", "session", primary=True, key="ev_to_session")
        return
    _detail(last["det"])


def _historical() -> None:
    choices = analytics.answer_choices()
    if choices.empty:
        with st.container(border=True):
            empty_state("No saved answers yet", "Complete an interview and every answer is saved here with its full evaluation.", "📋")
        nav_button("Start Interview", "setup", primary=True, key="ev_to_setup")
        return
    ids = [int(i) for i in choices["id"]]
    labels = {int(r.id): f"{r.when:%d %b %Y %H:%M} · Interview #{r.session_id} · {str(r.question or r.qid)[:70]} · {fmt100(r.score)}/100" for r in choices.itertuples()}
    want = S.get("eval_answer_id")
    idx = ids.index(want) if want in ids else 0
    aid = st.selectbox("Select a saved answer", ids, index=idx, format_func=lambda i: labels[i], key="ev_pick")
    st.caption("Saved answers are read-only: viewing them never changes your history.")
    det = tracker.answer_detail(aid)
    if not det:
        st.info("Details were not stored for this answer.")
        return
    _detail(det)


def _detail(det: dict) -> None:
    question_card(det["question"])
    st.caption(f"{det['type'].title()} · {det['difficulty']} · {det.get('skill') or 'general'}")
    with st.container(border=True):
        st.caption("YOUR ANSWER")
        st.write(det["answer"])
    fg = theme.TONES[theme.tone_for(det["score"])][0]
    st.markdown(f'<span class="kpi-label">Overall Score</span> <span style="font-size:2.2rem;font-weight:800;color:{fg}">{fmt100(det["score"])}</span> / 100', unsafe_allow_html=True)
    dimension_cards(det["dimensions"])
    section("Retrieved evidence")
    if det["evidence"]:
        for i, ev in enumerate(det["evidence"], 1):
            with st.expander(f"Evidence {i}: {ev.get('section') or 'Resume'} (page {ev.get('page') or '–'})"):
                evidence_card(i, ev)
    else:
        st.caption("No resume evidence matched this question.")
    section("Claim analysis")
    cl = det["claims"]
    st.markdown(badge_html(f"✓ Supported {cl['n_supported']}", "good") + badge_html(f"⚠ Partially Supported {cl['n_partial']}", "warn") + badge_html(f"✗ Unsupported {cl['n_unsupported']}", "bad"), unsafe_allow_html=True)
    for c in [c for c in cl["items"] if c["personal"]]:
        claim_card(c)
    if not cl["n_personal"]:
        st.caption("No personal experience claims were made in this answer.")
    section("Feedback")
    feedback_panel(det)
    section("Learn: correct answer and coaching")
    coaching_panel(det)


def _lab() -> None:
    ctx = state.ctx()
    if ctx is None:
        with st.container(border=True):
            empty_state("Resume needed", "Upload a resume and job description to use the Answer Lab.", "📄")
        nav_button("Go to Resume Analysis", "resume", primary=True, key="lab_to_resume")
        return
    section("Try your own question", "The classifier predicts its type; the answer is built only from your resume evidence.")
    q = st.text_input("Interview question", key="lab_q", placeholder="e.g. Tell me about a time you debugged a failing model.")
    if st.button("Classify and draft answer", key="lab_go", type="primary") and q.strip():
        predict_q, _ = state.predictors()
        label, conf = predict_q(q)
        item = dict(qid="custom", question=q.strip(), type=label, difficulty="Medium", skill=None, topic="", keypoints=[])
        ga = ctx.suggest_answer(item)
        S["lab_out"] = dict(label=label, conf=conf, text=ga.text, gaps=list(ga.gaps))
    out = S.get("lab_out")
    if out:
        st.markdown(badge_html(f"Predicted type: {out['label']}", "neutral") + badge_html(f"confidence {out['conf']:.0%}", "neutral"), unsafe_allow_html=True)
        st.markdown(out["text"].replace("\n", "  \n"))
        if out["gaps"]:
            st.warning("Resume gaps: " + ", ".join(out["gaps"]))
    st.divider()
    section("Check text against your resume", "Paste any answer to see which claims your resume supports.")
    txt = st.text_area("Text to check", key="lab_text", height=140)
    if st.button("Check claims", key="lab_check") and txt.strip():
        res = ctx.detector.check_answer(txt)
        st.markdown(badge_html(f"✓ Supported {res['n_supported']}", "good") + badge_html(f"⚠ Partial {res['n_partial']}", "warn") + badge_html(f"✗ Unsupported {res['n_flagged']}", "bad"), unsafe_allow_html=True)
        for r in res["results"]:
            if r.personal:
                claim_card(r.to_dict())
        if not res["n_personal"]:
            st.caption("No personal experience claims found.")


@state.safe_page
def render() -> None:
    page_header("Answer Evaluation", "Review how an answer was scored, what evidence backed it, and how to improve it.")
    t0, t1, t2 = st.tabs(["Current Answer", "Historical Answers", "Answer Lab"])
    with t0:
        _current()
    with t1:
        _historical()
    with t2:
        _lab()
