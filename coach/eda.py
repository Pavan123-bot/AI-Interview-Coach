"""Exploratory data analysis figures (matplotlib / seaborn)."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .taxonomy import extract_skills, skill_family

sns.set_theme(style="whitegrid")


def _skills_per_doc(texts):
    return [set(extract_skills(t)) for t in texts]


def resume_overview(resumes: pd.DataFrame):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    order = resumes["category"].value_counts()
    sns.barplot(x=order.values, y=order.index, ax=ax[0], color="#4C78A8"); ax[0].set_title("Resumes per category (class balance)")
    lens = resumes["text"].str.split().str.len()
    sns.histplot(lens, bins=25, ax=ax[1], color="#59A14F"); ax[1].set_title("Resume length (words)")
    sns.boxplot(data=resumes.assign(words=lens), x="years_experience", y="words", ax=ax[2], color="#F28E2B"); ax[2].set_title("Length by years of experience")
    fig.tight_layout(); return fig


def top_skills(resumes: pd.DataFrame, jds: pd.DataFrame, n=15):
    rs = Counter(s for st in _skills_per_doc(resumes["text"]) for s in st)
    js = Counter(s for st in _skills_per_doc(jds["text"]) for s in st)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a, c, t, col in [(ax[0], rs, "Most frequent skills in resumes", "#4C78A8"), (ax[1], js, "Most requested skills in job descriptions", "#E15759")]:
        top = c.most_common(n); sns.barplot(x=[v for _, v in top], y=[k for k, _ in top], ax=a, color=col); a.set_title(t)
    fig.tight_layout(); return fig


def skill_cooccurrence(resumes: pd.DataFrame, n=18):
    sets = _skills_per_doc(resumes["text"])
    cnt = Counter(s for st in sets for s in st)
    top = [s for s, _ in cnt.most_common(n)]
    M = pd.DataFrame(0, index=top, columns=top)
    for st in sets:
        for a, b in combinations([s for s in top if s in st], 2):
            M.loc[a, b] += 1; M.loc[b, a] += 1
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(M, cmap="Blues", ax=ax, square=True, cbar_kws={"shrink": .7}); ax.set_title("Skill co-occurrence in resumes")
    fig.tight_layout(); return fig


def role_skill_heatmap(jds: pd.DataFrame, n=20):
    rows = []
    for role, g in jds.groupby("role"):
        c = Counter(s for st in _skills_per_doc(g["text"]) for s in st)
        for s, v in c.items():
            rows.append((role, s, v / len(g)))
    df = pd.DataFrame(rows, columns=["role", "skill", "share"])
    top = df.groupby("skill")["share"].sum().nlargest(n).index
    piv = df[df.skill.isin(top)].pivot(index="skill", columns="role", values="share").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(piv, cmap="YlGnBu", ax=ax, annot=False); ax.set_title("Share of job descriptions mentioning each skill, by role")
    fig.tight_layout(); return fig


def question_overview(qb: pd.DataFrame, train_q: pd.DataFrame):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    c = train_q["type"].value_counts(); sns.barplot(x=c.index, y=c.values, ax=ax[0], color="#76B7B2"); ax[0].set_title("Training questions per type")
    qb = qb.assign(words=qb["question"].str.split().str.len())
    sns.boxplot(data=qb, x="type", y="words", ax=ax[1], color="#EDC948"); ax[1].set_title("Question length by type")
    ct = pd.crosstab(qb["type"], qb["difficulty"])[["Easy", "Medium", "Hard", "Expert"] if "Expert" in qb["difficulty"].unique() else ["Easy", "Medium", "Hard"]]
    sns.heatmap(ct, annot=True, fmt="d", cmap="Oranges", ax=ax[2], cbar=False); ax[2].set_title("Question bank: type x difficulty")
    fig.tight_layout(); return fig


def data_quality_table(data: dict) -> pd.DataFrame:
    rows = []
    for name in ("resumes", "jds", "questions", "train_questions"):
        df = data[name]
        txt = "text" if "text" in df.columns else "question"
        rows.append(dict(dataset=name, rows=len(df), duplicates=int(df[txt].duplicated().sum()), missing_text=int(df[txt].isna().sum()), empty=int((df[txt].astype(str).str.strip() == "").sum()),
                         avg_words=round(df[txt].astype(str).str.split().str.len().mean(), 1)))
    return pd.DataFrame(rows)
