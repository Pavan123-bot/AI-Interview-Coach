"""Dashboard: headline KPIs, skill mastery, trend, recent activity and recommended practice - all from the app state and the SQLite history."""
from __future__ import annotations
from datetime import datetime
import streamlit as st
import pandas as pd
from coach import analytics, history, tracker
from coach.recommender import recommend
from ui import charts, state
from ui.components import empty_state, fmt100, kpi_row, page_header, section, badge_html
from ui.navigation import nav_button

S = st.session_state


def _greeting() -> str:
    try:
        from zoneinfo import ZoneInfo
        tz = st.context.timezone
        h = datetime.now(ZoneInfo(tz)).hour if tz else datetime.now().hour
    except Exception:
        return "Welcome"
    return "Good morning" if h < 12 else "Good afternoon" if h < 18 else "Good evening"


@state.safe_page
def render() -> None:
    ctx, prof = state.ctx(), state.profile()
    name = prof.name if prof and prof.name else "there"
    page_header(f"{_greeting()}, {name}", "Your AI Interview Preparation Dashboard")
    ov = analytics.overview()
    rd = state.current_readiness()
    fit = ctx.fit if ctx else None

    kpi_row([
        dict(label="Job Fit Score", value=f"{fit['overall']:.0f}%" if fit else "—", sub=fit["label"] if fit else "Add a job description", tone=("good" if fit and fit["overall"] >= 70 else "warn") if fit else None),
        dict(label="Interview Readiness", value=f"{rd:.0f}%" if rd is not None else "—", sub="from your answers, job fit and mastery" if rd is not None else "Complete an interview to unlock"),
        dict(label="Average Answer Score", value=f"{fmt100(ov['avg_score'])} / 100" if ov else "—", sub=f"{ov['n_answers']} answer(s)" if ov else "No answers yet"),
        dict(label="Questions Completed", value=ov["n_answers"] if ov else 0, sub=f"{ov['n_sessions']} session(s)" if ov else "Start your first interview"),
        dict(label="Evidence Grounding", value=f"{ov['avg_grounding']:.0f}%" if ov and ov["avg_grounding"] is not None else "—", sub="claims backed by your resume" if ov else "No answers yet"),
        dict(label="Current Difficulty", value=state.current_difficulty() or "—", sub="adapts to your answers"),
    ], per_row=3)

    c = st.columns(4)
    with c[0]:
        nav_button("Start Interview", "setup", primary=True, key="dash_start", icon="🎤")
    with c[1]:
        nav_button("Analyze Resume", "resume", key="dash_resume", icon="📄")
    with c[2]:
        nav_button("Check Job Fit", "jobfit", key="dash_fit", icon="💼")
    with c[3]:
        nav_button("View Progress", "progress", key="dash_progress", icon="📊")

    if not prof and not ov:
        with st.container(border=True):
            empty_state("Upload your resume to begin", "Your resume becomes the knowledge base for every question, answer and claim check.", "📄")
        return

    # ---- persistent history
    dd = history.dashboard_deltas()
    section("Interview History", "Saved interviews: they stay here after you close the app")
    if dd is None:
        with st.container(border=True):
            empty_state("No previous interviews yet", "Complete your first interview to build your history.", "🕘")
    else:
        L, P = dd["latest"], dd["previous"]
        chg = lambda c, p_, unit="": "—" if p_ is None else f"{c - p_:+.0f}{unit}"
        kpi_row([dict(label="Latest Interview Score", value=f"{L['score']:.0f} / 100", sub=L["date"]),
                 dict(label="Previous Interview Score", value=f"{P['score']:.0f} / 100" if P else "—", sub=P["date"] if P else "Complete another interview to unlock comparison."),
                 dict(label="Score Change", value=chg(L["score"], P["score"] if P else None, " pts"), tone=None if not P else "good" if L["score"] > P["score"] else "bad" if L["score"] < P["score"] else None),
                 dict(label="Current Readiness", value=f"{L['readiness']:.0f}%" if L["readiness"] is not None else "—", sub="latest finished interview"),
                 dict(label="Previous Readiness", value=f"{P['readiness']:.0f}%" if P and P["readiness"] is not None else "—"),
                 dict(label="Readiness Change", value=chg(L["readiness"], P["readiness"], " pts") if P and L["readiness"] is not None and P["readiness"] is not None else "—"),
                 dict(label="Questions Completed", value=dd["n_answers"], sub="all saved interviews"),
                 dict(label="Total Interviews", value=dd["n_sessions"])], per_row=4)
        section("Progress Since Last Interview")
        with st.container(border=True):
            if P is None:
                st.info("Complete another interview to unlock comparison.")
            else:
                for lab, k, unit in (("Overall Score", "score", "/100"), ("Evidence Grounding", "grounding", "%"), ("Technical", "technical", "/100"), ("Communication", "communication", "/100"), ("Resume Alignment", "alignment", "%")):
                    if L[k] is not None and P[k] is not None:
                        d = L[k] - P[k]
                        st.markdown(f"**{lab}** &nbsp; {P[k]:.0f}{unit} → {L[k]:.0f}{unit} &nbsp; " + badge_html(f"{d:+.0f}", "good" if d > 0 else "bad" if d < 0 else "neutral"), unsafe_allow_html=True)
        nav_button("Open Interview History", "history", key="dash_history", icon="🕘")
    # ---- skill mastery
    section("Skill Mastery", "Strongest and weakest skills, calculated from your interview answers")
    tbl = tracker.load_mastery_tracker().table()
    assessed = tbl[tbl["questions"] > 0].sort_values("current_pct", ascending=False)
    with st.container(border=True):
        if assessed.empty:
            empty_state("No skills assessed yet", "Complete your first interview to see skill mastery.", "📈")
        else:
            a, b = st.columns([3, 2])
            a.plotly_chart(charts.hbar(assessed, "current_pct", "skill", height=max(220, 38 * len(assessed))), width="stretch")
            with b:
                st.markdown("**Strongest**")
                st.markdown("".join(badge_html(f"{r.skill} {r.current_pct:.0f}%", "good") for r in assessed.head(3).itertuples()), unsafe_allow_html=True)
                st.markdown("**Weakest**")
                st.markdown("".join(badge_html(f"{r.skill} {r.current_pct:.0f}%", "bad" if r.current_pct < 50 else "warn") for r in assessed.tail(3).iloc[::-1].itertuples()), unsafe_allow_html=True)
    # ---- trend
    section("Performance Trend", "Answer score over your interview sessions")
    with st.container(border=True):
        ss = tracker.sessions()
        ss = ss[ss["n_answers"] > 0] if len(ss) else ss
        a = analytics.answers_frame()
        if len(ss) >= 2:
            d = ss.assign(score=ss["avg_score"], session=ss["id"].astype(str))
            st.plotly_chart(charts.line(d, "session", "score", "Average score per session (/100)", ymax=100), width="stretch")
        elif len(a) >= 2:
            d = a.assign(score=a["score"])
            st.plotly_chart(charts.line(d, "n", "score", "Answer score within your first session (/100)", ymax=100), width="stretch")
        else:
            empty_state("Not enough data yet", "Complete more interviews to unlock the performance trend.", "📉")
    # ---- recent activity
    section("Recent Performance")
    act = analytics.recent_activity()
    if act.empty:
        with st.container(border=True):
            empty_state("No interview activity yet", "Complete your first interview to see performance analytics.", "🕘")
    else:
        st.dataframe(act, hide_index=True, width="stretch", column_config={"Score": st.column_config.NumberColumn("Score /100", format="%.0f")})
    # ---- recommended practice
    section("Recommended Practice", "Based on your job-fit gaps and interview results")
    mt = state.session().mastery_table() if state.session() else None
    recs = recommend(fit, mt, state.bank()) if fit else []
    if not recs:
        with st.container(border=True):
            empty_state("No recommendations yet", "Add a target job description to find your skill gaps." if not fit else "You have no gaps to practise right now.", "🎯")
    for r in recs[:3]:
        with st.expander(f"{r['topic'].title()} · priority {r['priority']}"):
            st.write("**Why:**", r["why"])
            for q in r["practice_questions"]:
                st.write("•", q)
