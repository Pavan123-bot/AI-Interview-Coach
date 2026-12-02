"""Interview History: saved sessions, a full read-only replay of any session, old-vs-new comparison, trends, question-level history and repeated weaknesses.
All data comes from the persisted SQLite history (coach/history.py); viewing never modifies it."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from coach import config, history, tracker
from coach.synth import disp
from ui import charts, state, theme
from ui.cards import claim_card, coaching_panel, evidence_card
from ui.components import badge_html, empty_state, fmt100, kpi_row, page_header, section
from ui.navigation import nav_button

S = st.session_state
EMPTY = "No previous interviews yet. Complete your first interview to build your history."
ARROW = {"up": ("↑ Improved", "good"), "same": ("→ No major change", "neutral"), "down": ("↓ Decreased", "bad"), "n/a": ("–", "neutral")}


def _fmt(v, unit="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:.0f}{unit}"


def _sessions_tab(sl: pd.DataFrame) -> None:
    for r in sl.itertuples():
        with st.container(border=True):
            a, b, c, d = st.columns([2, 2, 2, 1.2])
            a.markdown(f"**{r.date}**  \n{r.start_time}")
            b.markdown(f"**{r.role or 'Interview'}**  \nMode: {r.mode or '–'}")
            c.markdown(f"{int(r.questions_completed)} Questions  \nAverage: **{r.avg_score:.0f}/100**")
            d.markdown(f"Readiness: **{_fmt(r.readiness, '%')}**  \nDifficulty: {r.final_difficulty or '–'}")
            if st.button("View Session", key=f"hist_view_{r.id}"):
                S["hist_sid"] = int(r.id)
    sid = S.get("hist_sid")
    if sid in set(sl["id"]):
        _session_view(sl[sl["id"] == sid].iloc[0])


def _session_view(row) -> None:
    sid = int(row["id"])
    st.divider()
    section(f"Session #{sid}: {row['date']} {row['start_time']}")
    kpi_row([dict(label="Target Role", value=row["role"] or "–"), dict(label="Interview Mode", value=row["mode"] or "–", sub=f"configured difficulty: {row['difficulty_cfg'] or '–'}"),
             dict(label="Questions Completed", value=f"{int(row['questions_completed'])} / {int(row['n_questions']) if pd.notna(row['n_questions']) else '–'}"),
             dict(label="Average Score", value=f"{row['avg_score']:.0f} / 100", tone=theme.tone_for(row["avg_score"])),
             dict(label="Readiness", value=_fmt(row["readiness"], "%")),
             dict(label="Final Difficulty", value=row["final_difficulty"] or "–", sub="Ended " + str(row["end_time"]) if pd.notna(row["ended"]) else "Not formally ended")], per_row=3)
    path = history.difficulty_path(sid)
    st.markdown("**Difficulty progression:** " + " → ".join(path))
    st.markdown("**Skills practised:** " + (", ".join(row["skills"]) or "–"))
    for i, rr in enumerate(history.responses(sid).itertuples(), 1):
        r = history.response(int(rr.id))
        with st.container(border=True):
            st.markdown(f"**Q{i}.** {r['question']}")
            st.markdown(badge_html(str(r["qtype"]).title(), "primary") + badge_html(str(r["difficulty"])) + badge_html(f"Score {r['score']:.0f}/100", theme.tone_for(r["score"])) +
                        (badge_html("🎤 voice") if r.get("input_mode") == "voice" else ""), unsafe_allow_html=True)
            st.caption("YOUR ANSWER")
            st.write(r["answer"])
            e1, e2, e3, e4 = st.tabs(["Feedback", "Evidence", "Claims", "Improved Answer"])
            with e1:
                a, b, c = st.columns(3)
                with a:
                    st.markdown("**Strengths**")
                    for x in r["strengths"] or ["–"]: st.write("✅", x)
                with b:
                    st.markdown("**Weaknesses**")
                    for x in r["weaknesses"] or ["–"]: st.write("🔧", x)
                with c:
                    st.markdown("**Missing concepts**")
                    for x in r["missing_concepts"] or ["None"]: st.write("⬜", x)
                st.caption(" · ".join(f"{lab}: {_fmt(r[col])}" for col, lab in history.DIMS))
                if r.get("level_reason"):
                    st.caption(f"Difficulty: {r['level_before']} → {r['level_after']}. {r['level_reason']}")
                if r.get("skill_cur") is not None:
                    st.caption(f"Skill {r['skill']}: mastery {r['skill_prev'] * 100:.0f}% → {r['skill_cur'] * 100:.0f}% ({r['skill_change']:+.1f} pts)")
            with e2:
                if r["evidence"]:
                    for k, ev in enumerate(r["evidence"], 1):
                        evidence_card(k, ev)
                else:
                    st.caption("No evidence was saved for this answer.")
            with e3:
                st.markdown(badge_html(f"✓ Supported {r['n_supported'] or 0}", "good") + badge_html(f"⚠ Partial {r['n_partial'] or 0}", "warn") + badge_html(f"✗ Unsupported {r['n_unsupported'] or 0}", "bad"), unsafe_allow_html=True)
                for cl in [c for c in r["claims"] if c["personal"]]:
                    claim_card(cl)
            with e4:
                st.markdown((r["improved_answer"] or "Not saved.").replace("\n", "  \n"))
                det = tracker.answer_detail(int(rr.id))
                if det and det.get("coaching"):
                    with st.expander("Full coaching (short answer, points to remember, follow-up)"):
                        coaching_panel(det)


def _compare_tab(sl: pd.DataFrame) -> None:
    if len(sl) < 2:
        st.info("Complete another interview to unlock comparison.")
        return
    labels = {int(r.id): history.session_label(sl.loc[i]) for i, r in sl.iterrows()}
    ids = list(labels)
    c1, c2 = st.columns(2)
    prev = c1.selectbox("Previous session", ids, index=min(1, len(ids) - 1), format_func=labels.get, key="cmp_prev")
    cur = c2.selectbox("Current session", ids, index=0, format_func=labels.get, key="cmp_cur")
    if prev == cur:
        st.warning("Choose two different sessions to compare.")
        return
    rows = history.compare_sessions(prev, cur)
    o = rows[0]
    if o["change"] is not None:
        kpi_row([dict(label="Overall Score: Previous", value=_fmt(o["previous"], " / 100")), dict(label="Overall Score: Current", value=_fmt(o["current"], " / 100")),
                 dict(label="Change", value=f"{o['change']:+.1f}", sub=ARROW[o["status"]][0], tone=ARROW[o["status"]][1])], per_row=3)
    st.dataframe([dict(Metric=r["metric"], Previous=_fmt(r["previous"]), Current=_fmt(r["current"]), Change="–" if r["change"] is None else f"{r['change']:+.1f}", Status=ARROW[r["status"]][0]) for r in rows],
                 hide_index=True, width="stretch")
    meta = history.compare_meta(prev, cur)
    st.dataframe([dict(Metric=m["metric"], Previous=_fmt(m["previous"]) if not isinstance(m["previous"], str) else m["previous"], Current=_fmt(m["current"]) if not isinstance(m["current"], str) else m["current"],
                       Change="–" if m["change"] is None else (f"{m['change']:+.0f}" if m["metric"] != "Final difficulty" else f"{m['change']:+d} level(s)"), Status=ARROW[m["status"]][0]) for m in meta],
                 hide_index=True, width="stretch")
    st.caption("“No major change” means the difference is within the normal variation between answers in the two sessions (one standard error); with fewer than two answers it means the shown values are equal.")
    section("Skill progress")
    sc = history.skill_compare(prev, cur)
    if not sc["rows"]:
        st.caption("No skill mastery was recorded for these sessions.")
        return
    st.dataframe([dict(Skill=r["skill"], Previous="Not assessed" if r["previous"] is None else _fmt(r["previous"], "%"), Current="Not assessed" if r["current"] is None else _fmt(r["current"], "%"), Change="–" if r["change"] is None else f"{r['change']:+.0f}%", Level=r["level"]) for r in sc["rows"]],
                 hide_index=True, width="stretch")
    a, b, c = st.columns(3)
    a.markdown("**Strongest improvement**  \n" + (f"{sc['best']['skill']} {sc['best']['change']:+.0f}%" if sc["best"] else "None"))
    b.markdown("**Biggest decline**  \n" + (f"{sc['worst']['skill']} {sc['worst']['change']:+.0f}%" if sc["worst"] else "None"))
    c.markdown("**Skills requiring more practice**  \n" + (", ".join(f"{r['skill']} ({r['current']:.0f}%)" for r in sc["needs_practice"]) or "None"))


def _trend_tab() -> None:
    t = history.trend()
    if t.empty:
        st.info(EMPTY)
        return
    done = t.dropna(subset=["Readiness"])
    kpi_row([dict(label="Interviews", value=len(t)), dict(label="Questions completed", value=int(t["n"].sum())),
             dict(label="Latest average score", value=f"{t.iloc[-1]['overall']:.0f} / 100"),
             dict(label="Latest readiness", value=f"{done.iloc[-1]['Readiness']:.0f}%" if len(done) else "–")], per_row=4)
    if len(t) == 1:
        st.info("Complete additional interviews to see your performance trend.")
        return
    st.plotly_chart(charts.line(t, "label", "overall", "Average score per interview", ymax=100), width="stretch")
    c1, c2 = st.columns(2)
    for col, lab, w in (("Technical", "Technical score", c1), ("Communication", "Communication", c2), ("Evidence Grounding", "Evidence grounding", c1), ("Resume Alignment", "Resume alignment", c2)):
        with w:
            st.plotly_chart(charts.line(t, "label", col, lab, ymax=100, height=260), width="stretch")
    if len(done) >= 2:
        st.plotly_chart(charts.line(done, "label", "Readiness", "Readiness per finished interview (%)", ymax=100, height=260), width="stretch")
    else:
        st.caption("Readiness is recorded when an interview is finished; finish at least two interviews to see its trend.")
    mt = history.mastery_trend()
    if mt["session_id"].nunique() >= 2 if len(mt) else False:
        st.plotly_chart(charts.line(mt, "label", "mastery", "Skill mastery after each interview (%)", ymax=100, color="skill", height=360), width="stretch")


def _answers_tab() -> None:
    allq = history.question_history()
    if allq.empty:
        st.info(EMPTY)
        return
    c = st.columns(3)
    role = c[0].selectbox("Target Role", ["All"] + sorted(allq["role"].dropna().unique()), key="qh_role")
    cat = c[1].selectbox("Category", ["All"] + sorted(allq["qtype"].dropna().unique()), format_func=str.title, key="qh_cat")
    skill = c[2].selectbox("Skill", ["All"] + sorted(allq["skill"].dropna().unique()), key="qh_skill")
    c = st.columns(3)
    diff = c[0].selectbox("Difficulty", ["All"] + config.DIFFICULTY_LEVELS, key="qh_diff")
    rng = c[1].slider("Score range", 0, 100, (0, 100), key="qh_score")
    d0, d1 = allq["when"].dt.date.min(), allq["when"].dt.date.max()
    dates = c[2].date_input("Date", (d0, d1), min_value=d0, max_value=d1, key="qh_date")
    text = st.text_input("Search question text", key="qh_text")
    df_from, df_to = (dates[0], dates[-1]) if isinstance(dates, (list, tuple)) and len(dates) else (d0, d1)
    q = history.question_history(role=None if role == "All" else role, category=None if cat == "All" else cat, skill=None if skill == "All" else skill,
                                 difficulty=None if diff == "All" else diff, score_range=rng, date_from=df_from, date_to=df_to, text=text.strip() or None)
    st.caption(f"{len(q)} of {len(allq)} saved answers")
    if q.empty:
        st.info("No saved answers match these filters.")
    for rr in q.head(30).itertuples():
        r = history.response(int(rr.id))
        with st.expander(f"{rr.when:%d %b %Y} · {str(r['question'])[:90]} · {r['score']:.0f}/100"):
            st.markdown(f"**Question:** {r['question']}")
            st.caption("PREVIOUS ANSWER")
            st.write(r["answer"])
            st.markdown(f"Score **{r['score']:.0f}/100** · Evidence grounding **{_fmt(r['s_evidence_grounding'], '%')}** · Unsupported claims **{r['n_unsupported'] or 0}**")
            st.markdown("**Improved answer**")
            st.markdown((r["improved_answer"] or "Not saved.").replace("\n", "  \n"))
    if len(q) > 30:
        st.caption("Showing the 30 newest matches. Narrow the filters to see others.")


def _weak_tab() -> None:
    w = history.weaknesses()
    if not w:
        st.info(f"No repeated weaknesses found yet. A pattern needs at least {history.MIN_ANSWERS} answers across {history.MIN_SESSIONS} interviews with an average below {history.WEAK_BELOW}/100.")
        return
    for x in w:
        with st.container(border=True):
            st.write("⚠️ " + x["text"])
            if x.get("recommendation"):
                st.caption("Recommended practice: " + x["recommendation"])
    st.caption(f"Patterns are detected from saved answers only (at least {history.MIN_ANSWERS} answers in {history.MIN_SESSIONS}+ interviews, average below {history.WEAK_BELOW}/100).")


@state.safe_page
def render() -> None:
    page_header("Interview History", "Every saved interview, answer and evaluation. Past records are read-only.")
    sl = history.session_list()
    if sl.empty:
        with st.container(border=True):
            empty_state("No interview history", EMPTY, "🕘")
        nav_button("Start Interview", "setup", primary=True, key="hist_start")
        return
    t = st.tabs(["Sessions", "Compare Sessions", "Performance Trend", "Question History", "Repeated Weaknesses"])
    with t[0]:
        _sessions_tab(sl)
    with t[1]:
        _compare_tab(sl)
    with t[2]:
        _trend_tab()
    with t[3]:
        _answers_tab()
    with t[4]:
        _weak_tab()
    st.caption("Stored locally in a SQLite file on this computer (see Settings → Data & Privacy).")
