"""End-of-interview summary and PDF report.  Everything is computed from the answers stored for the session; nothing is estimated or invented."""
from __future__ import annotations
import io
import json
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd
from . import tracker
from .synth import disp


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def interview_summary(session_id: int, skipped: int = 0, path=None) -> dict | None:
    """None when the session has no answers."""
    a = tracker.answers(path, session_id=session_id)
    if a.empty:
        return None
    dets = [json.loads(e) if isinstance(e, str) and e else None for e in a["evaluation"]]
    a = a.assign(det=dets)
    by_topic = a.groupby("topic").agg(avg=("score", "mean"), n=("score", "size")).reset_index()
    by_topic["name"] = by_topic["topic"].map(lambda t: disp(t) if isinstance(t, str) else "General")
    by_topic = by_topic.sort_values("avg", ascending=False)
    topics = [dict(topic=r.name, avg=round(r.avg, 1), n=int(r.n)) for r in by_topic.itertuples()]
    strong = [t for t in topics if t["avg"] >= 60][:3]
    weak = [t for t in reversed(topics) if t["avg"] < 60][:3] or topics[-1:]
    tech = a[a["qtype"] == "technical"]
    dim = lambda k: _mean([d["dimensions"][k] for d in dets if d])
    missed = Counter(k["point"] for d in dets if d for k in d["keypoints"] if not k["hit"])
    mastery = tracker.load_mastery_tracker(path).table()
    mastery = mastery[mastery["questions"] > 0]
    recs = []
    for t in weak:
        recs.append(f"Revise {t['topic']} (average {t['avg']:.0f}/100 over {t['n']} question(s)).")
    for p, n in missed.most_common(3):
        recs.append(f"Study this concept, which you missed: {p}.")
    flagged = int((a["flagged"] > 0).sum())
    if flagged:
        recs.append(f"{flagged} answer(s) contained claims your resume does not support. Only describe experience you can back up.")
    comm = dim("communication")
    if comm is not None and comm < 60:
        recs.append("Improve clarity: aim for 60-150 words with a clear structure.")
    for _, r in mastery.sort_values("current_pct").head(2).iterrows():
        recs.append(r["recommended_practice"])
    return dict(session_id=session_id, attempted=int(len(a)), skipped=int(skipped), avg_score=float(a["score"].mean()),
                best=dict(q=str(a.loc[a["score"].idxmax(), "question"] or ""), score=float(a["score"].max())),
                strongest=strong, weakest=weak, topics=topics,
                technical_score=float(tech["score"].mean()) if len(tech) else None, technical_correctness=dim("technical"),
                communication=comm, relevance=dim("relevance"), completeness=dim("completeness"), grounding=dim("evidence_grounding"),
                mastery=[dict(skill=r["skill"], pct=r["current_pct"], level=r["level"], n=int(r["questions"])) for _, r in mastery.iterrows()],
                recommendations=list(dict.fromkeys(recs)),
                answers=[dict(n=i + 1, question=str(r["question"] or r["qid"]), type=str(r["qtype"]), difficulty=str(r["difficulty"]), score=float(r["score"]))
                         for i, (_, r) in enumerate(a.iterrows())])


def build_pdf(summary: dict, candidate: str = "", role: str = "", readiness: float | None = None) -> bytes:
    """A readable PDF of the summary (reportlab)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape as esc
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Interview report")
    f = lambda v: "–" if v is None else f"{v:.0f}"
    el = [Paragraph("Interview Report", ss["Title"]),
          Paragraph(esc(f"{candidate or 'Candidate'} · {role or 'Target role'} · {datetime.now():%d %b %Y %H:%M}"), ss["Normal"]), Spacer(1, 10)]
    kp = [["Questions attempted", str(summary["attempted"]), "Skipped", str(summary["skipped"])],
          ["Average score", f"{f(summary['avg_score'])} / 100", "Readiness", f"{f(readiness)}%" if readiness is not None else "–"],
          ["Technical performance", f"{f(summary['technical_score'])} / 100", "Communication (clarity)", f"{f(summary['communication'])} / 100"]]
    t = Table(kp, colWidths=[4.5 * cm, 3.5 * cm, 4.5 * cm, 4 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.lightgrey), ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke), ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
                           ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    el += [t, Spacer(1, 10)]
    def bullets(title, items):
        nonlocal el
        el.append(Paragraph(title, ss["Heading3"]))
        for i in items or ["None."]:
            el.append(Paragraph("• " + esc(i), ss["Normal"]))
    bullets("Strongest topics", [f"{x['topic']}: {x['avg']:.0f}/100 ({x['n']} question(s))" for x in summary["strongest"]])
    bullets("Weakest topics", [f"{x['topic']}: {x['avg']:.0f}/100 ({x['n']} question(s))" for x in summary["weakest"]])
    bullets("Skill mastery", [f"{m['skill']}: {m['pct']:.0f}% ({m['level']})" for m in summary["mastery"]])
    bullets("Recommendations", summary["recommendations"])
    el.append(Paragraph("Answers", ss["Heading3"]))
    rows = [["#", "Question", "Type", "Level", "Score"]] + [[str(a["n"]), Paragraph(esc(a["question"]), ss["BodyText"]), a["type"].title(), a["difficulty"], f"{a['score']:.0f}"] for a in summary["answers"]]
    t2 = Table(rows, colWidths=[.8 * cm, 9 * cm, 2.4 * cm, 2 * cm, 1.6 * cm], repeatRows=1)
    t2.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke), ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    el += [t2, Spacer(1, 8), Paragraph("Scores come from this app's heuristic evaluator and are for practice only; they have not been validated against human interviewers.", ss["Italic"])]
    doc.build(el)
    return buf.getvalue()
