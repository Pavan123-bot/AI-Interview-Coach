"""Job Fit: add a job description, see the match score, skill-by-skill comparison and what to improve."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from coach.config import SAMPLE_DIR
from coach.job_parser import parse_job
from coach.jobfit import score_fit
from coach.roles import target_role_for_job
from coach.synth import disp
from coach.text_utils import read_any
from coach.validation import ValidationError
from ui import charts, state
from ui.components import badge_html, empty_state, kpi_row, page_header, section
from ui.navigation import nav_button

S = st.session_state
MATCH = {"matched": "✓ Matched", "partial": "~ Partial", "missing": "✗ Missing"}


def _jd_input() -> None:
    with st.container(border=True):
        src = st.radio("Job description source", ["Paste text", "Upload file", "Use a sample"], horizontal=True, key="jd_src", label_visibility="collapsed")
        text = ""
        if src == "Paste text":
            text = st.text_area("Paste the job description", height=220, key="jd_paste")
        elif src == "Upload file":
            up = st.file_uploader("Upload a job description (PDF, DOCX or TXT)", type=["pdf", "docx", "txt", "md"], key="jd_up")
            if up is not None:
                try:
                    text = read_any(up, up.name)
                except Exception as e:
                    state.log.warning("upload rejected: %s", type(e).__name__)
                    st.error(str(e) if isinstance(e, ValidationError) else "This file could not be read. Please upload a text-based PDF, DOCX or TXT file, or paste the text instead.", icon="⚠️")
        else:
            names = sorted(p.name for p in SAMPLE_DIR.glob("sample_job*.txt"))
            f = st.selectbox("Sample job description", names, key="jd_sample")
            text = (SAMPLE_DIR / f).read_text(encoding="utf-8") if f else ""
        if st.button("Analyze Job Fit", type="primary", key="jd_go", disabled=not text.strip()):
            with st.spinner("Matching your resume against the job..."):
                state.set_job(text)
            st.success("Job fit calculated.")


def _carry_role(role: str) -> None:
    state.cfg()["role"] = role
    S["setup_role"] = role


@state.safe_page
def render() -> None:
    page_header("Job Fit Analysis", "See how well your resume matches a target job and what to work on.")
    if state.profile() is None:
        with st.container(border=True):
            empty_state("Upload your resume to begin", "Job fit needs your resume first.", "📄")
        nav_button("Go to Resume Analysis", "resume", primary=True, key="fit_to_resume")
        return
    _jd_input()
    ctx = state.ctx()
    if ctx is None:
        with st.container(border=True):
            empty_state("Add a target job description to calculate your job fit", "Paste or upload a job description above.", "💼")
        return
    f, job = ctx.fit, ctx.job
    section(f"Job Match Score · {job.title}")
    a, b = st.columns([1, 2])
    with a, st.container(border=True):
        st.plotly_chart(charts.gauge(f["overall"], f["label"]), width="stretch")
    with b, st.container(border=True):
        comp = pd.DataFrame({"component": [k.replace("_", " ").title() for k in f["components"]], "score": list(f["components"].values())})
        st.plotly_chart(charts.hbar(comp, "score", "component", "Score components (0-100)", height=260), width="stretch")
    kpi_row([dict(label="Matched skills", value=len(f["matched"]), tone="good"), dict(label="Partial matches", value=len(f["partial"]), tone="warn"),
             dict(label="Missing skills", value=len(f["missing"]), tone="bad")], per_row=3)

    section("Skill-by-skill comparison")
    rows = [dict(Skill=disp(r["skill"]), Resume=r["note"] or ("not found on resume" if r["status"] == "missing" else "found"),
                 **{"Job Requirement": f"{r['kind'].title()} (weight {r['weight']:.1f})"}, Match=MATCH[r["status"]]) for r in f["rows"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Why You Match**")
        for line in f["explanation"]:
            st.write("•", line)
        for r in f["matched"][:6]:
            st.markdown(badge_html(f"{disp(r['skill'])}: {r['note']}", "good"), unsafe_allow_html=True)
        if not f["matched"]:
            st.caption("No matched skills yet.")
    with c2, st.container(border=True):
        st.markdown("**What You Should Improve**")
        for r in f["missing"] + f["partial"]:
            tone = "bad" if r["status"] == "missing" else "warn"
            st.markdown(badge_html(("Missing: " if r["status"] == "missing" else "Partial: ") + disp(r["skill"]), tone) + (f'<span class="ev-meta"> {r["note"]}</span>' if r["note"] else ""), unsafe_allow_html=True)
        if not f["missing"] and not f["partial"]:
            st.caption("Nothing to improve: every job skill is matched.")

    role = target_role_for_job(job.title, job.role_family)
    st.write("")
    nav_button(f"Start Interview for This Role ({role})", "setup", primary=True, key="fit_start", icon="🎤", before=lambda: _carry_role(role))

    with st.expander("Compare with another job description"):
        jd2 = st.text_area("Paste a second job description", height=150, key="jd2")
        if st.button("Compare fit", key="jd2_go") and jd2.strip():
            j2 = parse_job(jd2)
            f2 = score_fit(ctx.profile, j2)
            st.write(f"Fit for **{j2.title}**: **{f2['overall']}** ({f2['label']}) vs current target **{f['overall']}**")
            st.write("Missing required skills:", ", ".join(disp(r["skill"]) for r in f2["missing"] if r["kind"] == "required") or "none")
