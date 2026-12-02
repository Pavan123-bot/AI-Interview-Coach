"""Single source of truth for the look of the app: colours, spacing, typography, CSS and chart styling.
Change a value here and every page changes; no page contains its own CSS."""
from __future__ import annotations
import streamlit as st

# ---- palette (one accent colour + neutrals + three status colours)
PRIMARY = "#4F46E5"
PRIMARY_DARK = "#4338CA"
PRIMARY_SOFT = "#EEF2FF"
INK = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
BG = "#F8FAFC"
CARD = "#FFFFFF"
GOOD, GOOD_SOFT = "#059669", "#D1FAE5"
WARN, WARN_SOFT = "#B45309", "#FEF3C7"
BAD, BAD_SOFT = "#DC2626", "#FEE2E2"
NEUTRAL_SOFT = "#F1F5F9"
# ---- scale
RADIUS = "14px"
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Roboto, 'Helvetica Neue', Arial, sans-serif"
TONES = {"good": (GOOD, GOOD_SOFT), "warn": (WARN, WARN_SOFT), "bad": (BAD, BAD_SOFT), "primary": (PRIMARY_DARK, PRIMARY_SOFT), "neutral": (MUTED, NEUTRAL_SOFT)}
CHART_COLORS = [PRIMARY, "#0EA5E9", "#14B8A6", "#F59E0B", "#94A3B8", "#A78BFA"]

_CSS = f"""
<style>
html, body, [class*="css"], .stApp {{ font-family: {FONT}; color: {INK}; }}
.stApp {{ background: {BG}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; color: {INK}; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
.brand {{ display:flex; align-items:center; gap:.6rem; margin-bottom:.9rem; }}
.brand-logo {{ width:36px; height:36px; border-radius:10px; background:{PRIMARY}; color:#fff; display:flex; align-items:center; justify-content:center; font-size:1.2rem; }}
.brand-name {{ font-weight:700; font-size:1.05rem; line-height:1.1; }}
.brand-sub {{ font-size:.72rem; color:{MUTED}; }}
.profile {{ background:{PRIMARY_SOFT}; border:1px solid {BORDER}; border-radius:{RADIUS}; padding:.75rem .85rem; margin-bottom:.8rem; }}
.profile-row {{ display:flex; justify-content:space-between; gap:.5rem; font-size:.8rem; padding:.12rem 0; }}
.profile-row span:first-child {{ color:{MUTED}; }}
.profile-row span:last-child {{ font-weight:600; text-align:right; }}

/* page header */
.page-title {{ font-size:1.9rem; font-weight:750; margin:0; }}
.page-sub {{ color:{MUTED}; font-size:1rem; margin:.15rem 0 1.1rem 0; }}
.sec-title {{ font-size:1.05rem; font-weight:700; margin:1.6rem 0 .1rem 0; }}
.sec-sub {{ color:{MUTED}; font-size:.85rem; margin-bottom:.6rem; }}

/* cards: every st.container(border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:{CARD}; border:1px solid {BORDER} !important; border-radius:{RADIUS} !important; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
.kpi {{ background:{CARD}; border:1px solid {BORDER}; border-radius:{RADIUS}; padding:.95rem 1.05rem; box-shadow:0 1px 2px rgba(15,23,42,.04); height:100%; }}
.kpi-label {{ color:{MUTED}; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }}
.kpi-value {{ font-size:1.75rem; font-weight:750; line-height:1.25; margin-top:.15rem; }}
.kpi-sub {{ color:{MUTED}; font-size:.8rem; margin-top:.1rem; }}
.score-card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:{RADIUS}; padding:.7rem .85rem; text-align:left; }}
.score-card .v {{ font-size:1.4rem; font-weight:750; }}
.score-card .l {{ color:{MUTED}; font-size:.75rem; font-weight:600; }}
.bar {{ height:8px; background:{NEUTRAL_SOFT}; border-radius:99px; overflow:hidden; margin-top:.35rem; }}
.bar > div {{ height:100%; border-radius:99px; }}
.badge {{ display:inline-block; padding:.12rem .55rem; border-radius:99px; font-size:.74rem; font-weight:600; margin:0 .25rem .25rem 0; white-space:nowrap; }}
.chip {{ display:inline-block; padding:.18rem .6rem; border-radius:8px; font-size:.8rem; margin:0 .3rem .3rem 0; background:{PRIMARY_SOFT}; color:{PRIMARY_DARK}; border:1px solid #E0E7FF; }}
.q-card {{ background:{CARD}; border:1px solid {BORDER}; border-left:4px solid {PRIMARY}; border-radius:{RADIUS}; padding:1.3rem 1.4rem; margin:.6rem 0 1rem 0; }}
.q-card .q {{ font-size:1.35rem; font-weight:650; line-height:1.4; }}
.live {{ display:inline-flex; align-items:center; gap:.4rem; font-size:.78rem; font-weight:700; letter-spacing:.06em; color:{GOOD}; }}
.live::before {{ content:""; width:8px; height:8px; border-radius:50%; background:{GOOD}; display:inline-block; }}
.ev-meta {{ color:{MUTED}; font-size:.8rem; }}
.empty {{ text-align:center; padding:2.2rem 1rem; color:{MUTED}; }}
.empty .t {{ color:{INK}; font-weight:650; font-size:1.05rem; margin-bottom:.2rem; }}
.claim {{ border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; border-left:4px solid; }}

/* controls */
div.stButton > button, div.stDownloadButton > button {{ border-radius:10px; font-weight:600; border:1px solid {BORDER}; }}
div.stButton > button[kind="primary"] {{ background:{PRIMARY}; border-color:{PRIMARY}; color:#fff; }}
div.stButton > button[kind="primary"]:hover {{ background:{PRIMARY_DARK}; border-color:{PRIMARY_DARK}; }}
button[data-baseweb="tab"] {{ font-weight:600; }}
div[data-testid="stExpander"] {{ border:1px solid {BORDER}; border-radius:12px; background:{CARD}; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:12px; }}
@media (max-width: 900px) {{ .block-container {{ padding-left:1rem; padding-right:1rem; }} .kpi-value {{ font-size:1.4rem; }} .page-title {{ font-size:1.5rem; }} }}
</style>
"""


def inject_css() -> None:
    """Called once from the entry point (streamlit_app.py)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def tone_for(score: float | None) -> str:
    """good / warn / bad for a 0-100 value (same thresholds everywhere)."""
    if score is None:
        return "neutral"
    return "good" if score >= 70 else "warn" if score >= 50 else "bad"


def plotly_layout(fig, height: int = 300, legend: bool = True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), font=dict(family=FONT, color=INK, size=13), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", colorway=CHART_COLORS, showlegend=legend, title=dict(font=dict(size=14), x=0.0),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor=BORDER, zeroline=False)
    fig.update_yaxes(gridcolor=BORDER, zeroline=False)
    return fig
