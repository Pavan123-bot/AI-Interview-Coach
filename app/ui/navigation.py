"""Navigation: page registry, sidebar (brand, candidate card, links, Start Interview) and programmatic page changes."""
from __future__ import annotations
import importlib
import streamlit as st
from . import state
from .components import esc

# key, title, emoji, module, url
PAGE_DEFS = [("dashboard", "Dashboard", "🎯", "dashboard", "dashboard"),
             ("resume", "Resume Analysis", "📄", "resume_analysis", "resume-analysis"),
             ("jobfit", "Job Fit", "💼", "job_fit", "job-fit"),
             ("setup", "Interview Setup", "🎤", "interview_setup", "interview-setup"),
             ("session", "Interview Session", "🧠", "interview_session", "interview-session"),
             ("evaluation", "Answer Evaluation", "📋", "answer_evaluation", "answer-evaluation"),
             ("mastery", "Skill Mastery", "📈", "skill_mastery", "skill-mastery"),
             ("progress", "Progress & Analytics", "📊", "progress_analytics", "progress-analytics"),
             ("history", "Interview History", "🕘", "interview_history", "interview-history"),
             ("bank", "Question Bank", "❓", "question_bank", "question-bank"),
             ("models", "Model Performance", "🤖", "model_performance", "model-performance"),
             ("settings", "Settings / About", "⚙️", "settings", "settings")]
_REG: dict[str, st.Page] = {}


def _make_runner(key: str, module: str):
    def _run():
        importlib.import_module(f"pages.{module}").render()
    _run.__name__ = f"page_{key}"
    return _run


def build_pages() -> list[st.Page]:
    _REG.clear()
    for key, title, icon, module, url in PAGE_DEFS:
        _REG[key] = st.Page(_make_runner(key, module), title=title, icon=icon, url_path=url, default=(key == "dashboard"))
    return list(_REG.values())


def go(key: str) -> None:
    """Switch to a page (every navigation button uses this)."""
    st.switch_page(_REG[key])


def consume_goto() -> None:
    """Pages/callbacks set S['_goto'] (callbacks cannot switch pages directly); the entry point performs the switch."""
    target = st.session_state.pop("_goto", None)
    if target:
        go(target)


def nav_button(label: str, target: str, *, primary: bool = False, key: str, icon: str | None = None, before=None, disabled: bool = False) -> None:
    """A button that really navigates.  `before` runs first (e.g. store the job context)."""
    if st.button(label, key=key, type="primary" if primary else "secondary", icon=icon, width="stretch", disabled=disabled):
        if before:
            before()
        go(target)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-logo">🎯</div><div><div class="brand-name">AI Interview Coach</div>'
                    '<div class="brand-sub">Evidence-grounded · Adaptive</div></div></div>', unsafe_allow_html=True)
        prof = state.profile()
        rd = state.current_readiness()
        rows = [("Candidate", prof.name if prof else "—"), ("Target Role", state.target_role_label() or "—"),
                ("Interview Readiness", f"{rd:.0f}%" if rd is not None else "—"), ("Current Difficulty", state.current_difficulty() or "—")]
        st.markdown('<div class="profile">' + "".join(f'<div class="profile-row"><span>{esc(a)}</span><span>{esc(b)}</span></div>' for a, b in rows) + "</div>", unsafe_allow_html=True)
        if st.button("▶  Start Interview", key="sb_start", type="primary", width="stretch"):
            go("setup")
        for key, title, icon, _, _ in PAGE_DEFS:
            st.page_link(_REG[key], label=title, icon=icon, width="stretch")
