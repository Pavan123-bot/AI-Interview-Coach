"""Question Bank: browse and practise the questions the adaptive engine draws from."""
from __future__ import annotations
import streamlit as st
from coach import config, roles
from coach.synth import disp
from ui import state
from ui.components import badge_html, empty_state, esc, page_header
from ui.navigation import go

S = st.session_state


@state.safe_page
def render() -> None:
    page_header("Question Bank", "Every interview question, with the skill and difficulty it belongs to.")
    bank = state.bank().copy()
    bank["skill_name"] = bank["skill"].map(lambda s: disp(s) if isinstance(s, str) else "")
    c = st.columns(5)
    cat = c[0].selectbox("Category", ["All"] + sorted(bank["type"].unique()), format_func=str.title, key="qb_cat")
    dif = c[1].selectbox("Difficulty", ["All"] + config.DIFFICULTY_LEVELS, key="qb_dif")
    skl = c[2].selectbox("Skill", ["All"] + sorted(x for x in bank["skill_name"].unique() if x), key="qb_skill")
    rol = c[3].selectbox("Target Role", ["All"] + list(config.TARGET_ROLES), key="qb_role")
    mod = c[4].selectbox("Interview Mode", ["All"] + list(config.MODE_TYPES), key="qb_mode")
    txt = st.text_input("Search questions", key="qb_search", placeholder="Search by keyword…")
    df = bank
    if cat != "All": df = df[df["type"] == cat]
    if dif != "All": df = df[df["difficulty"] == dif]
    if skl != "All": df = df[df["skill_name"] == skl]
    if rol != "All": df = df[df["skill"].map(lambda s: roles.role_weight(rol, s) > 0 if isinstance(s, str) else True)]
    if mod != "All": df = df[df["type"].isin(config.MODE_TYPES[mod])]
    if txt.strip(): df = df[df["question"].str.contains(txt.strip(), case=False, regex=False)]
    st.caption(f"{len(df)} of {len(bank)} questions")
    if df.empty:
        with st.container(border=True):
            empty_state("No questions match", "Try removing a filter.", "🔍")
        return
    ctx = state.ctx()
    shown = df.head(25)
    for r in shown.itertuples():
        with st.container(border=True):
            st.markdown(badge_html(r.type.title(), "primary") + badge_html(r.difficulty) + (badge_html(r.skill_name) if r.skill_name else ""), unsafe_allow_html=True)
            st.write(r.question)
            with st.expander("Key points"):
                for p in str(r.key_points).split(";"):
                    if p.strip(): st.write("•", p.strip())
            if st.button("Practice this question", key=f"qb_p_{r.qid}", disabled=ctx is None, help=None if ctx else "Upload your resume first to practise."):
                try:
                    state.practice_question(r._asdict() | {"skill": r.skill})
                    go("session")
                except Exception as e:  # validation errors etc.
                    st.error(f"Could not start practice: {e}")
    if len(df) > len(shown):
        st.caption(f"Showing the first {len(shown)}. Narrow the filters to see others.")
