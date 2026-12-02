"""Reusable UI building blocks (no business logic).  Dynamic text is always HTML-escaped."""
from __future__ import annotations
import html
import streamlit as st
from . import theme


def esc(x) -> str:
    return html.escape(str(x))


def fmt100(score100: float | None, digits: int = 0) -> str:
    """Answer scores are stored and shown on a 0-100 scale."""
    return "-" if score100 is None else f"{score100:.{digits}f}"


def pct(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{x:.{digits}f}%"


def page_header(title: str, subtitle: str = "", badge: tuple[str, str] | None = None) -> None:
    b = badge_html(*badge) if badge else ""
    st.markdown(f'<div class="page-title">{esc(title)} {b}</div><div class="page-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="sec-title">{esc(title)}</div>' + (f'<div class="sec-sub">{esc(subtitle)}</div>' if subtitle else ""), unsafe_allow_html=True)


def badge_html(text: str, tone: str = "neutral") -> str:
    fg, bg = theme.TONES.get(tone, theme.TONES["neutral"])
    return f'<span class="badge" style="color:{fg};background:{bg}">{esc(text)}</span>'


def badge(text: str, tone: str = "neutral") -> None:
    st.markdown(badge_html(text, tone), unsafe_allow_html=True)


def chips(items, empty: str = "None detected") -> None:
    items = list(items)
    st.markdown("".join(f'<span class="chip">{esc(i)}</span>' for i in items) if items else f'<span class="ev-meta">{esc(empty)}</span>', unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", tone: str | None = None, help: str | None = None) -> None:
    color = f"color:{theme.TONES[tone][0]};" if tone in theme.TONES and tone != "neutral" else ""
    tip = f' title="{esc(help)}"' if help else ""
    st.markdown(f'<div class="kpi"{tip}><div class="kpi-label">{esc(label)}</div><div class="kpi-value" style="{color}">{esc(value)}</div>'
                f'<div class="kpi-sub">{esc(sub) if sub else "&nbsp;"}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[dict], per_row: int = 3) -> None:
    """items: dicts with label, value, sub, tone, help.  Wraps to several rows so it stays usable on narrow windows."""
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, it in zip(cols, items[start:start + per_row]):
            with col:
                kpi(**it)
        st.write("")


def score_card(label: str, score100: float | None, help: str | None = None) -> None:
    tone = theme.tone_for(score100)
    fg = theme.TONES[tone][0]
    width = 0 if score100 is None else max(0, min(100, score100))
    tip = f' title="{esc(help)}"' if help else ""
    st.markdown(f'<div class="score-card"{tip}><div class="l">{esc(label)}</div><div class="v" style="color:{fg}">{fmt100(score100)}<span style="font-size:.8rem;color:{theme.MUTED}"> / 100</span></div>'
                f'<div class="bar"><div style="width:{width}%;background:{fg}"></div></div></div>', unsafe_allow_html=True)


def progress(label: str, value_pct: float | None, right: str = "", tone: str | None = None) -> None:
    v = 0 if value_pct is None else max(0, min(100, value_pct))
    fg = theme.TONES[tone or theme.tone_for(value_pct)][0]
    st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:.85rem;margin-top:.5rem"><span style="font-weight:600">{esc(label)}</span><span style="color:{theme.MUTED}">{esc(right or pct(value_pct))}</span></div>'
                f'<div class="bar"><div style="width:{v}%;background:{fg}"></div></div>', unsafe_allow_html=True)


def empty_state(title: str, message: str, icon: str = "📭") -> None:
    st.markdown(f'<div class="empty"><div style="font-size:2rem">{icon}</div><div class="t">{esc(title)}</div><div>{esc(message)}</div></div>', unsafe_allow_html=True)


def friendly_error(message: str) -> None:
    st.error(message, icon="⚠️")
