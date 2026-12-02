"""Skill Mastery: the ten tracked skills, loaded from the persisted mastery events."""
from __future__ import annotations
import streamlit as st
from coach import tracker
from coach.recommender import recommend
from ui import charts, state
from ui.cards import mastery_card
from ui.components import empty_state, kpi_row, page_header, section
from ui.navigation import nav_button


@state.safe_page
def render() -> None:
    page_header("Skill Mastery", "Ten tracked skills, updated after every answer you give.")
    tbl = tracker.load_mastery_tracker().table()
    done = tbl[tbl["questions"] > 0]
    if done.empty:
        with st.container(border=True):
            empty_state("No skills assessed yet", "Complete an interview to see your mastery per skill.", "📈")
        nav_button("Start Interview", "setup", primary=True, key="sm_start")
    else:
        top, low = done.sort_values("current_pct").iloc[-1], done.sort_values("current_pct").iloc[0]
        kpi_row([dict(label="Skills Assessed", value=f"{len(done)} / {len(tbl)}"),
                 dict(label="Strongest", value=top["skill"], sub=f"{top['current_pct']:.0f}% · {top['level']}", tone="good"),
                 dict(label="Weakest", value=low["skill"], sub=f"{low['current_pct']:.0f}% · {low['level']}", tone="warn" if low["current_pct"] >= 50 else "bad")])
        st.plotly_chart(charts.hbar(done, "current_pct", "skill", "Current mastery (%)", height=60 + 38 * len(done)), width="stretch")
    section("All skills")
    cols = st.columns(2)
    for i, (_, row) in enumerate(tbl.sort_values(["questions", "current_pct"], ascending=False).iterrows()):
        with cols[i % 2]:
            mastery_card(row)
    with st.expander("Detailed table"):
        st.dataframe(tbl.drop(columns=["why", "recommended_practice"]), hide_index=True, width="stretch")
    sess = state.session()
    if sess is not None and state.ctx() is not None:
        section("Recommended practice", "From your job-fit gaps and current interview results")
        recs = recommend(state.ctx().fit, sess.mastery_table(), state.bank())
        if not recs:
            st.caption("No recommendations right now.")
        for r in recs[:4]:
            with st.expander(f"{r['topic'].title()} · priority {r['priority']}"):
                st.write("**Why:**", r["why"])
                for p in r["study_checklist"]:
                    st.write("☐", p)
