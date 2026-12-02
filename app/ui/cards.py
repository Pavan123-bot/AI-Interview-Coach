"""Domain cards built from the components (evidence, claims, question, mastery, interview header)."""
from __future__ import annotations
import streamlit as st
from . import theme
from .components import esc, badge_html, fmt100, progress, score_card

DIM_LABELS = [("technical", "Technical Correctness", "Coverage of the reference key points for this question (the app checks coverage, not arbitrary facts)."),
              ("relevance", "Relevance", "How closely the answer addresses the question."),
              ("completeness", "Completeness", "Share of reference key points fully covered (with STAR structure for behavioural / project questions)."),
              ("communication", "Communication", "Clarity and length of the answer."),
              ("resume_alignment", "Resume Alignment", "How well the answer matches skills and evidence on your resume."),
              ("evidence_grounding", "Evidence Grounding", "Share of your personal claims that are backed by your resume.")]
CLAIM_STYLE = {"supported": ("✓ Supported", "good"), "partial": ("⚠ Partially Supported", "warn"), "unsupported": ("✗ Unsupported", "bad"), "general": ("General statement", "neutral")}


def dimension_cards(dims: dict) -> None:
    cols = st.columns(3)
    for i, (key, label, tip) in enumerate(DIM_LABELS):
        with cols[i % 3]:
            score_card(label, dims.get(key), tip)
            st.write("")


def interview_banner(n: int, total: int, difficulty: str, category: str, skill: str) -> None:
    st.markdown('<span class="live">INTERVIEW IN PROGRESS</span>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:1.1rem;font-weight:700;margin:.3rem 0 .2rem 0">Question {n} of {total}</div>', unsafe_allow_html=True)
    st.progress(min(1.0, (n - 1) / max(1, total)))
    st.markdown(badge_html(f"Difficulty: {difficulty}", "primary") + badge_html(f"Category: {category}") + badge_html(f"Skill: {skill}"), unsafe_allow_html=True)


def question_card(text: str) -> None:
    st.markdown(f'<div class="q-card"><div class="q">{esc(text)}</div></div>', unsafe_allow_html=True)


def evidence_card(i: int, ev: dict) -> None:
    with st.container(border=True):
        st.markdown(f'**Evidence #{i}** &nbsp; ' + badge_html(f"Section: {ev['section'].title()}", "primary") + badge_html(f"Page: {ev['page']}") +
                    badge_html(f"Retrieval {ev['retrieval_score']:.2f}") + badge_html(f"Rerank {ev['rerank_score']:.2f}", "good"), unsafe_allow_html=True)
        st.write(ev["text"])


def claim_card(c: dict) -> None:
    label, tone = CLAIM_STYLE.get(c["verdict"], CLAIM_STYLE["general"])
    fg, bg = theme.TONES[tone]
    st.markdown(f'<div class="claim" style="background:{bg};border-color:{fg}"><div style="font-weight:700;color:{fg};font-size:.85rem">{esc(label)}</div>'
                f'<div style="margin:.15rem 0">{esc(c["sentence"])}</div><div class="ev-meta">{esc(c["explanation"])}</div></div>', unsafe_allow_html=True)
    for p in c.get("parts", []):
        st.caption(f"↳ {p['label']}: {p['sentence']}")


def mastery_card(row) -> None:
    with st.container(border=True):
        a, b = st.columns([3, 2])
        a.markdown(f"**{esc(row['skill'])}**  " + badge_html(row["level"], "primary" if row["questions"] else "neutral"), unsafe_allow_html=True)
        b.markdown(f'<div style="text-align:right" class="ev-meta">{row["questions"]} question(s) · {row["trend"]}</div>', unsafe_allow_html=True)
        if not row["questions"]:
            st.caption("Not assessed yet. " + row["recommended_practice"])
            return
        progress("Current", row["current_pct"])
        if row["questions"]:
            ch = row["change_pts"]
            st.markdown(f'<span class="ev-meta">Previous: {row["previous_pct"]:.0f}% &nbsp;·&nbsp; Current: {row["current_pct"]:.0f}% &nbsp;·&nbsp; Change: </span>'
                        + badge_html(f"{ch:+.0f}%", "good" if ch > 0 else "bad" if ch < 0 else "neutral") + f'<span class="ev-meta"> &nbsp;·&nbsp; Avg score {fmt100(row["avg_score"])}/100</span>', unsafe_allow_html=True)
        st.caption(row["why"])
        st.caption("Recommended practice: " + row["recommended_practice"])


def feedback_panel(det: dict) -> None:
    """Strengths, weaknesses, missing concepts, incorrect statements, unsupported claims and suggestions for one evaluated answer."""
    fb, co = det["feedback"], det.get("coaching") or {}
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Strengths**")
        for x in fb["strengths"] or ["Keep going: add more specifics."]:
            st.write("✅", x)
    with b:
        st.markdown("**Weaknesses**")
        for x in fb["improvements"] or ["No major weaknesses found."]:
            st.write("🔧", x)
    with c:
        st.markdown("**Missing Concepts**")
        missing = co.get("missing_concepts", [k["point"] for k in det["keypoints"] if not k["hit"]])
        for x in missing or ["All reference concepts were covered."]:
            st.write("⬜" if missing else "✅", x)
    st.markdown("**Incorrect or unsupported statements**")
    inc = co.get("incorrect_statements")
    if inc:
        for x in inc:
            st.write("⚠️", x)
    else:
        st.write("✅ None detected.")
    st.caption("The app flags personal claims your resume does not support and sentences that appear to contradict a reference key point. It cannot fact-check every technical statement, so verify unusual claims yourself.")
    st.markdown("**Suggestions for improvement**")
    for x in fb["improvements"] or ["Try a harder question next."]:
        st.write("➡️", x)


def coaching_panel(det: dict) -> None:
    """The eight-part learning view: original answer, score, mistakes, missing concepts, improved answer, short answer, key points, follow-up."""
    co = det.get("coaching")
    if not co:
        st.info("Coaching details were not stored for this older answer.")
        return
    st.markdown("**1. Your original answer**")
    with st.container(border=True):
        st.write(det["answer"])
        if det.get("input_mode") == "voice":
            st.caption("🎤 Spoken answer (as transcribed and edited by you)")
    st.markdown(f"**2. Evaluation score:** {fmt100(det['score'])} / 100")
    st.markdown("**3. What went wrong**")
    for m in co["mistakes"] or ["No significant mistakes found."]:
        st.write("•", m)
    st.markdown("**4. Important concepts you missed**")
    for m in co["missing_concepts"] or ["None: you covered all key points."]:
        st.write("•", m)
    st.markdown("**5. Correct and improved sample answer**")
    st.caption("General concepts come from the reference answer; personal statements come only from your resume. Placeholders mark what you must fill in truthfully." if co["has_reference"] else
               "Built from the question's key points and your resume evidence only; nothing is invented.")
    st.markdown(det["improved_answer"].replace("\n", "  \n"))
    if det["improved_meta"]["gaps"]:
        st.warning("Resume gaps for this topic: " + ", ".join(det["improved_meta"]["gaps"]))
    st.markdown("**6. Short interview-ready answer**")
    st.success(co["short_answer"])
    st.markdown("**7. Important points to remember**")
    for r in co["remember"]:
        st.write("•", r)
    st.markdown("**8. Suggested follow-up question**")
    st.info(co["follow_up"])
