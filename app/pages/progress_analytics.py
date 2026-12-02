"""Progress & Analytics: every chart is computed from the stored interview history; nothing is simulated."""
from __future__ import annotations
import streamlit as st
from coach import analytics, report, tracker
from coach.config import DIFFICULTY_LEVELS
from ui import charts, state, theme
from ui.components import badge_html, empty_state, fmt100, kpi_row, page_header, pct, section
from ui.navigation import nav_button

S = st.session_state
MORE = "Complete more interviews to unlock this analysis."


def _summary(sm: dict, fin: dict, meta: dict) -> None:
    section("Interview Results")
    kpi_row([dict(label="Questions Attempted", value=sm["attempted"], sub=f"{sm['skipped']} skipped"),
             dict(label="Average Score", value=f"{fmt100(sm['avg_score'])} / 100", tone=theme.tone_for(sm["avg_score"])),
             dict(label="Technical Performance", value=f"{fmt100(sm['technical_score'])} / 100" if sm["technical_score"] is not None else "–", sub="technical questions only"),
             dict(label="Communication (Clarity)", value=f"{fmt100(sm['communication'])} / 100" if sm["communication"] is not None else "–"),
             dict(label="Interview Readiness", value=pct(fin["score"]) if fin and fin.get("score") is not None else "–"),
             dict(label="Evidence Grounding", value=f"{fmt100(sm['grounding'])} %" if sm["grounding"] is not None else "–")], per_row=3)
    a, b = st.columns(2)
    with a:
        st.markdown("**Strongest topics**")
        for t in sm["strongest"] or [None]:
            st.write("💪 " + (f"{t['topic']}: {t['avg']:.0f}/100" if t else "None above 60/100 yet."))
    with b:
        st.markdown("**Weakest topics**")
        for t in sm["weakest"]:
            st.write("🎯 " + f"{t['topic']}: {t['avg']:.0f}/100")
    if sm["mastery"]:
        st.markdown("**Skill mastery after this interview**")
        st.dataframe([dict(Skill=m["skill"], Mastery=f"{m['pct']:.0f}%", Level=m["level"], Questions=m["n"]) for m in sm["mastery"]], hide_index=True, width="stretch")
    st.markdown("**Recommendations for improvement**")
    for r in sm["recommendations"] or ["Keep practising with harder questions."]:
        st.write("➡️", r)
    try:
        pdf = report.build_pdf(sm, meta.get("candidate", ""), meta.get("role", ""), fin.get("score") if fin else None)
        st.download_button("⬇️ Download PDF report", pdf, file_name="interview_report.pdf", mime="application/pdf", key="pa_pdf")
    except Exception:
        state.log.exception("pdf failed")
        st.warning("The PDF report could not be created. The results above are still available.")
    st.divider()


def _need(msg: str = MORE) -> None:
    with st.container(border=True):
        empty_state("Not enough data yet", msg, "📊")


@state.safe_page
def render() -> None:
    page_header("Progress & Analytics", "How your answers, difficulty and evidence grounding change over time.")
    fin = S.get("finished")
    if fin:
        st.success("Interview finished. Here is how it went and how your progress looks overall.", icon="🏁")
        if S.get("summary"):
            _summary(S["summary"], fin, S.get("summary_meta", {}))
    ov = analytics.overview()
    if ov is None:
        with st.container(border=True):
            empty_state("No interview history yet", "Complete an interview to see analytics.", "📊")
        nav_button("Start Interview", "setup", primary=True, key="pa_start")
        return
    kpi_row([dict(label="Interviews", value=ov["n_sessions"]), dict(label="Answers", value=ov["n_answers"]),
             dict(label="Average Score", value=f"{fmt100(ov['avg_score'])} / 100", tone=theme.tone_for(ov["avg_score"])),
             dict(label="Evidence Grounding", value=pct(ov["avg_grounding"]) if ov["avg_grounding"] is not None else "–"),
             dict(label="Answers With Flagged Claims", value=ov["flagged_answers"], tone="bad" if ov["flagged_answers"] else "good"),
             dict(label="Latest Readiness", value=pct(ov["last_readiness"]) if ov["last_readiness"] is not None else "–")], per_row=3)
    a = analytics.answers_frame()
    s = tracker.sessions()
    c1, c2 = st.columns(2)
    with c1:
        section("Score over time")
        if len(a) >= 2:
            st.plotly_chart(charts.line(a.assign(score10=a["score"]), "n", "score10", "Answer score (/100)", ymax=100), width="stretch")
        else:
            _need()
    with c2:
        section("Skill mastery")
        tbl = tracker.load_mastery_tracker().table()
        tbl = tbl[tbl["questions"] > 0]
        if len(tbl):
            st.plotly_chart(charts.hbar(tbl, "current_pct", "skill", "Current mastery (%)", height=300), width="stretch")
        else:
            _need()
    c3, c4 = st.columns(2)
    with c3:
        section("Performance by category")
        cp = analytics.category_performance()
        if len(cp):
            cp = cp.assign(category=cp["category"].str.title(), score10=cp["avg_score"])
            st.plotly_chart(charts.vbar(cp, "category", "score10", "Average score (/100)", ymax=100), width="stretch")
        else:
            _need()
    with c4:
        section("Difficulty progression")
        dp = analytics.difficulty_progression()
        if len(dp) >= 2:
            st.plotly_chart(charts.difficulty_steps(dp, DIFFICULTY_LEVELS, "Difficulty of each question"), width="stretch")
        else:
            _need()
    c5, c6 = st.columns(2)
    with c5:
        section("Supported vs unsupported claims")
        cb = analytics.claims_by_session()
        if len(cb):
            cb = cb.assign(session=("Interview " + cb["session_id"].astype(str)))
            st.plotly_chart(charts.stacked_bar(cb, "session", ["supported", "partial", "unsupported"], dict(supported="Supported", partial="Partially supported", unsupported="Unsupported"),
                                               [theme.GOOD, theme.WARN, theme.BAD], "Personal claims per interview"), width="stretch")
        else:
            _need()
    with c6:
        section("Question performance")
        if len(a) >= 1:
            q = a.assign(label=a["n"].astype(str) + ". " + a["question"].fillna(a["qid"]).str.slice(0, 40), score10=a["score"]).tail(12)
            st.plotly_chart(charts.hbar(q, "score10", "label", "Latest answers (/100)", height=320, xmax=100), width="stretch")
        else:
            _need()
    section("Interview history")
    if len(s):
        h = s[s["n_answers"] > 0]
        st.dataframe(h.assign(avg=(h["avg_score"]).round(1))[["id", "started", "n_answers", "avg", "readiness"]].rename(columns=dict(id="Interview", started="Started", n_answers="Answers", avg="Avg score /100", readiness="Readiness")),
                     hide_index=True, width="stretch")
    nav_button("Review answers in detail", "evaluation", key="pa_eval", icon="📋")
