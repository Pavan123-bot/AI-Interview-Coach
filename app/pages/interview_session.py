"""Interview Session: the live interview.  Questions come from the adaptive engine; every score comes from the backend evaluator."""
from __future__ import annotations
import streamlit as st
from coach.synth import disp
from coach.validation import ValidationError
from ui import state
from ui.cards import claim_card, coaching_panel, dimension_cards, evidence_card, feedback_panel, interview_banner, question_card
from ui.components import badge_html, empty_state, esc, fmt100, page_header, section
from ui.navigation import go, nav_button
from ui import theme

S = st.session_state


def _result_panel(last: dict) -> None:
    det, rec = last["det"], last["rec"]
    tone = theme.tone_for(det["score"])
    fg = theme.TONES[tone][0]
    st.markdown(f'<div style="display:flex;align-items:baseline;gap:.8rem;margin-top:.4rem"><span class="kpi-label">Overall Score</span>'
                f'<span style="font-size:2.4rem;font-weight:800;color:{fg}">{fmt100(det["score"])}</span><span style="color:{theme.MUTED}">/ 100</span></div>', unsafe_allow_html=True)
    if det["penalty"]:
        st.warning(f"Score reduced by {det['penalty']:.0f} points because some statements are not supported by your resume.", icon="⚠️")
    dimension_cards(det["dimensions"])
    t1, t2, t3, t4 = st.tabs(["Feedback", "Evidence", "Claims", "Learn: Correct Answer"])
    with t1:
        feedback_panel(det)
        with st.expander("How your difficulty and skills changed"):
            st.write(f"Difficulty: **{rec['level_before']} → {rec['level_after']}**")
            for ch in rec.get("skill_changes", []):
                st.write("•", ch["reason"])
            if not rec.get("skill_changes"):
                st.caption("This question does not belong to one of the ten tracked skills.")
    with t2:
        st.caption("Resume evidence retrieved for this question (initial retrieval, then semantic reranking).")
        if det["evidence"]:
            for i, ev in enumerate(det["evidence"], 1):
                evidence_card(i, ev)
        else:
            empty_state("No matching resume evidence", "Your resume has no lines related to this question.", "🔎")
    with t3:
        cl = det["claims"]
        st.markdown(badge_html(f"✓ Supported {cl['n_supported']}", "good") + badge_html(f"⚠ Partially Supported {cl['n_partial']}", "warn") + badge_html(f"✗ Unsupported {cl['n_unsupported']}", "bad"), unsafe_allow_html=True)
        personal = [c for c in cl["items"] if c["personal"]]
        for c in personal:
            claim_card(c)
        if not personal:
            st.caption("Your answer contains no personal experience claims to verify.")
        general = [c for c in cl["items"] if not c["personal"]]
        if general:
            with st.expander(f"{len(general)} general statement(s) (not checked against the resume)"):
                for c in general:
                    st.write("•", c["sentence"])
    with t4:
        coaching_panel(det)


def _submit(text: str, via: str) -> None:
    """Both answer methods end here and use the same evaluation backend (state.submit_answer -> Context.evaluate_full)."""
    if not text.strip():
        st.warning("Please provide an answer before submitting.", icon="✍️")
        return
    try:
        with st.spinner("Evaluating your answer against your resume…"):
            state.submit_answer(text, via=via)
    except ValidationError as e:
        st.warning(str(e), icon="✍️")
        return
    st.rerun()


def _voice_tab() -> None:
    st.caption("1) Press the microphone and speak, 2) press stop, 3) transcribe, 4) edit the text if needed, 5) submit. You can always use the Type tab instead.")
    wav = st.audio_input("Record your answer", sample_rate=16000, key=f"rec_{S.get('audio_n', 0)}")
    if wav is not None:
        st.button("📝 Transcribe recording", key="ses_transcribe", on_click=state.transcribe_recording, args=(wav.getvalue(),), type="primary")
    if S.get("voice_error"):
        st.error(S["voice_error"] + " You can record again or switch to the Type tab.", icon="🎤")
    info = S.get("voice_info")
    if info:
        st.caption(f"Transcribed {info['seconds']}s of audio with {info['backend']} in {info['elapsed']}s.")
        if info["backend"] == "sphinx":
            st.warning("The offline recogniser is not very accurate. Please read the transcription carefully and fix any errors before submitting.", icon="✏️")
    if "voice_box" in S:
        st.text_area("Transcription (edit before submitting)", key="voice_box", height=180)
        if st.button("Submit Spoken Answer", type="primary", key="ses_submit_voice", width="stretch"):
            _submit(S.get("voice_box", ""), "voice")


@state.safe_page
def render() -> None:
    ctx, sess = state.ctx(), state.session()
    page_header("Interview Session", "Answer the question as you would in a real interview.")
    if ctx is None:
        with st.container(border=True):
            empty_state("Upload your resume to begin", "Add your resume and a job description first.", "📄")
        nav_button("Go to Resume Analysis", "resume", primary=True, key="ses_to_resume")
        return
    if sess is None:
        with st.container(border=True):
            empty_state("No interview in progress", "Configure your interview to begin.", "🎤")
        nav_button("Configure Your Interview", "setup", primary=True, key="ses_to_setup")
        return

    last, q = S.get("last"), S.get("current_q")
    total = state.run_cfg()["n_questions"]
    if q is None or (state.is_complete() and not last):
        with st.container(border=True):
            empty_state("Interview complete", f"You reached the end of this interview ({len(sess.history)} answered).", "🏁")
        st.button("Finish Interview", type="primary", key="ses_finish_done", on_click=state.end_interview)
        return

    answered = last is not None
    n = state.question_number() - (1 if answered else 0)
    interview_banner(n, total, q["difficulty"], q["type"].title(), disp(q["skill"]))
    question_card(q["question"])
    if not answered:
        with st.expander("Why this question?"):
            st.write(sess.last_reason or "Selected by the adaptive engine.")

    S.setdefault("answer_box", "")
    if answered:
        with st.container(border=True):
            st.caption("YOUR ANSWER")
            st.write(last["det"]["answer"])
    else:
        t_type, t_voice = st.tabs(["⌨️ Type answer", "🎤 Speak answer"])
        with t_type:
            a, b = st.columns([4, 1])
            with b:
                st.button("💡 Draft from my resume", key="ses_draft", on_click=state.suggest_into_box, width="stretch",
                          help="Fills the box with an answer built only from your resume evidence. Edit it with your real details.")
                meta = S.get("suggest_meta")
                if meta:
                    st.caption(f"Built from {meta['used']} resume line(s).")
                    if meta["gaps"]:
                        st.warning("Resume gaps: " + ", ".join(meta["gaps"]))
            with a:
                st.text_area("Your Answer", key="answer_box", height=220, placeholder="Type your answer here…")
            if st.button("Submit Answer", type="primary", key="ses_submit", width="stretch"):
                _submit(S.get("answer_box", ""), "text")
        with t_voice:
            _voice_tab()
        c2, c3 = st.columns(2)
        c2.button("Skip Question", key="ses_skip", on_click=state.next_question, kwargs=dict(skip=True), width="stretch")
        c3.button("End Interview", key="ses_end", on_click=state.end_interview, width="stretch")

    if answered:
        _result_panel(last)
        st.write("")
        done = state.is_complete()
        c1, c2, c3 = st.columns(3)
        if done:
            c1.button("Finish Interview", type="primary", key="ses_finish", on_click=state.end_interview, width="stretch")
        else:
            c1.button("Next Question", type="primary", key="ses_next", on_click=state.next_question, width="stretch")
        with c2:
            nav_button("View Detailed Evaluation", "evaluation", key="ses_to_eval", icon="📋")
        c3.button("End Interview", key="ses_end2", on_click=state.end_interview, width="stretch")
