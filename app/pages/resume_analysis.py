"""Resume Analysis: upload / paste / sample, overview cards, categorised skills, insights and the extracted text."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from coach.config import SAMPLE_DIR
from coach.taxonomy import DISPLAY_CATEGORIES, display_category
from coach.synth import disp
from coach.text_utils import read_any, read_pages
from coach.validation import ValidationError
from ui import charts, state
from ui.components import chips, empty_state, kpi_row, page_header, section
from ui.navigation import nav_button

S = st.session_state


def _sample_names() -> list[str]:
    return sorted(p.name for p in SAMPLE_DIR.glob("sample_resume*.txt"))


def _input_block() -> None:
    with st.container(border=True):
        src = st.radio("Resume source", ["Upload file", "Paste text", "Use a sample"], horizontal=True, key="res_src", label_visibility="collapsed")
        text, pages, fname = "", None, ""
        if src == "Upload file":
            up = st.file_uploader("Drag and drop your resume here (PDF, DOCX or TXT)", type=["pdf", "docx", "txt", "md"], key="res_up")
            if up is not None:
                try:
                    pages = read_pages(up, up.name)
                    up.seek(0)
                    text, fname = read_any(up, up.name), up.name
                except Exception as e:                      # ValidationError or an unreadable file
                    state.log.warning("upload rejected: %s", type(e).__name__)
                    st.error(str(e) if isinstance(e, ValidationError) else "This file could not be read. Please upload a text-based PDF, DOCX or TXT file, or paste the text instead.", icon="⚠️")
        elif src == "Paste text":
            text, fname = st.text_area("Paste your resume text", height=240, key="res_paste"), "pasted text"
        else:
            fname = st.selectbox("Sample resume", _sample_names(), key="res_sample")
            text = (SAMPLE_DIR / fname).read_text(encoding="utf-8") if fname else ""
            st.caption("Sample resumes are bundled example files for trying the app.")
        if st.button("Analyze Resume", type="primary", key="res_go", disabled=not text.strip()):
            with st.spinner("Parsing your resume and building the knowledge base..."):
                state.set_resume(text, pages, fname)
            st.success("Resume analysed.")


@state.safe_page
def render() -> None:
    page_header("Resume Analysis", "Upload your resume to build your interview knowledge base.")
    _input_block()
    p = state.profile()
    if p is None:
        with st.container(border=True):
            empty_state("Upload your resume to begin", "Add a file, paste text or try a sample above.", "📄")
        return
    section("Resume Overview")
    cols = st.columns(5)
    items = [("Name", p.name or "Not found", ""), ("Education", f"{len(p.education)} entr{'y' if len(p.education) == 1 else 'ies'}", "; ".join(p.education[:2])),
             ("Experience", f"{p.years_experience:g} yrs", "; ".join(e["title"] for e in p.experience[:2])), ("Projects", str(len(p.projects)), "; ".join(x["name"] for x in p.projects[:3])),
             ("Certifications", str(len(p.certifications)), "; ".join(p.certifications[:2]))]
    for col, (label, value, detail) in zip(cols, items):
        with col, st.container(border=True):
            st.caption(label.upper())
            st.markdown(f"**{value}**")
            st.caption(detail or "—")
    section("Skill Profile", "Detected skills grouped by category")
    groups: dict[str, list[str]] = {c: [] for c in DISPLAY_CATEGORIES}
    for s in p.skills:
        groups[display_category(s)].append(disp(s))
    shown = [(c, v) for c, v in groups.items() if v]
    if not shown:
        with st.container(border=True):
            empty_state("No skills detected", "Try adding a Skills section to your resume.", "🧩")
    else:
        cols = st.columns(2)
        for i, (cat, vals) in enumerate(shown):
            with cols[i % 2], st.container(border=True):
                st.markdown(f"**{cat}** · {len(vals)}")
                chips(sorted(vals))
    section("Resume Insights")
    kpi_row([dict(label="Skills detected", value=len(p.skills)), dict(label="Projects", value=len(p.projects)), dict(label="Experience entries", value=len(p.experience)),
             dict(label="Education entries", value=len(p.education)), dict(label="Resume length", value=f"{len(p.raw_text.split())} words", sub=f"{len(p.evidence)} evidence units indexed")], per_row=5)
    with st.expander("Best-matching role families (resume classifier)"):
        preds = state.predictors()[1](p.raw_text)
        df = pd.DataFrame(preds, columns=["role", "probability"])
        st.plotly_chart(charts.hbar(df, "probability", "role", height=260, xmax=1), width="stretch")
        st.caption("Trained on the bundled (synthetic) dataset: an indicator of career direction, not a hiring decision.")
    with st.expander("View Extracted Resume"):
        st.text_area("Extracted text", p.raw_text, height=300, disabled=True, label_visibility="collapsed")
    st.write("")
    c = st.columns(3)
    with c[0]:
        nav_button("Continue to Job Fit", "jobfit", primary=True, key="res_next", icon="💼")
