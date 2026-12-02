"""Interview Setup: role, mode, difficulty and number of questions; validated and stored before the session starts."""
from __future__ import annotations
import streamlit as st
from coach import config
from coach.validation import ValidationError
from ui import state, theme
from ui.components import badge_html, empty_state, page_header, section
from ui.navigation import go

S = st.session_state


def _on_change(field: str, widget_key: str) -> None:
    state.cfg()[field] = S[widget_key]


@state.safe_page
def render() -> None:
    page_header("Configure Your Interview", "Choose the role, style and difficulty. Questions are selected by the adaptive engine.")
    ctx = state.ctx()
    c = state.cfg()
    if ctx is None:
        with st.container(border=True):
            empty_state("Upload your resume to begin", "Add your resume and a target job description before starting an interview.", "📄")
        return
    S.setdefault("setup_role", c["role"]); S.setdefault("setup_mode", c["mode"]); S.setdefault("setup_diff", c["difficulty"]); S.setdefault("setup_n", c["n_questions"])
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.selectbox("Target Role", config.TARGET_ROLES, key="setup_role", on_change=_on_change, args=("role", "setup_role"),
                     help="Changes which skills are prioritised; questions themselves are not role-specific.")
        st.radio("Interview Mode", config.INTERVIEW_MODES, key="setup_mode", horizontal=True, on_change=_on_change, args=("mode", "setup_mode"))
        st.caption(state.MODE_HELP[S["setup_mode"]])
        st.radio("Difficulty", state.DIFFICULTY_CHOICES, key="setup_diff", horizontal=True, on_change=_on_change, args=("difficulty", "setup_diff"),
                 help="Adaptive starts from your experience level and moves up or down with your scores. A fixed level stays constant.")
        st.radio("Number of Questions", state.QUESTION_COUNTS, key="setup_n", horizontal=True, on_change=_on_change, args=("n_questions", "setup_n"))
    with right, st.container(border=True):
        st.markdown("**Your interview**")
        st.markdown(badge_html(S["setup_role"], "primary") + badge_html(S["setup_mode"]) + badge_html(S["setup_diff"]) + badge_html(f"{S['setup_n']} questions"), unsafe_allow_html=True)
        st.caption(f"Candidate: {ctx.profile.name} · Job: {ctx.job.title} · Job fit {ctx.fit['overall']:.0f}%")
        if S["setup_diff"] == "Adaptive":
            st.caption("Difficulty will rise after strong answers and fall after weak ones.")
        else:
            st.caption(f"Every question will be {S['setup_diff']}.")
        if st.button("Start Interview", type="primary", key="setup_start", width="stretch"):
            try:
                state.start_interview()
            except ValidationError as e:
                st.error(str(e), icon="⚠️")
            else:
                go("session")
    section("Interview modes")
    cols = st.columns(3)
    for i, (mode, text) in enumerate(state.MODE_HELP.items()):
        with cols[i % 3], st.container(border=True):
            sel = mode == S["setup_mode"]
            st.markdown(f"**{mode}** " + (badge_html("Selected", "primary") if sel else ""), unsafe_allow_html=True)
            st.caption(text)
