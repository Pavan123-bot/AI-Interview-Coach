"""Themed Plotly charts.  All functions take plain data (DataFrames / numbers) and return a figure."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from . import theme


def gauge(value: float, title: str = "", height: int = 240):
    tone = theme.TONES[theme.tone_for(value)][0]
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, number=dict(suffix="%", font=dict(size=40)), title=dict(text=title, font=dict(size=14)),
                                 gauge=dict(axis=dict(range=[0, 100], tickwidth=0), bar=dict(color=tone, thickness=0.28), bgcolor=theme.NEUTRAL_SOFT, borderwidth=0)))
    return theme.plotly_layout(fig, height, legend=False)


def hbar(df: pd.DataFrame, x: str, y: str, title: str = "", height: int = 300, xmax: float = 100, color: str | None = None):
    fig = px.bar(df, x=x, y=y, orientation="h", range_x=[0, xmax], color=color, title=title)
    fig.update_traces(marker_color=theme.PRIMARY) if color is None else None
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title=None)
    return theme.plotly_layout(fig, height, legend=color is not None)


def line(df: pd.DataFrame, x: str, y, title: str = "", height: int = 300, ymax: float | None = 100, color: str | None = None):
    fig = px.line(df, x=x, y=y, color=color, markers=True, title=title)
    if ymax:
        fig.update_yaxes(range=[0, ymax])
    return theme.plotly_layout(fig, height, legend=color is not None or isinstance(y, list))


def stacked_bar(df: pd.DataFrame, x: str, cols: list[str], names: dict, colors: list[str], title: str = "", height: int = 300):
    fig = go.Figure()
    for c, col in zip(cols, colors):
        fig.add_bar(x=df[x].astype(str), y=df[c], name=names[c], marker_color=col)
    fig.update_layout(barmode="stack", title=title)
    return theme.plotly_layout(fig, height)


def vbar(df: pd.DataFrame, x: str, y: str, title: str = "", height: int = 300, ymax: float | None = 100):
    fig = px.bar(df, x=x, y=y, title=title)
    fig.update_traces(marker_color=theme.PRIMARY)
    if ymax:
        fig.update_yaxes(range=[0, ymax])
    return theme.plotly_layout(fig, height, legend=False)


def difficulty_steps(df: pd.DataFrame, levels: list[str], title: str = "", height: int = 280):
    fig = go.Figure(go.Scatter(x=df["n"], y=df["difficulty_idx"], mode="lines+markers", line=dict(shape="hv", color=theme.PRIMARY), marker=dict(size=8)))
    fig.update_yaxes(tickvals=list(range(len(levels))), ticktext=levels, range=[-0.4, len(levels) - 0.6])
    fig.update_xaxes(title="Question #", dtick=1)
    fig.update_layout(title=title)
    return theme.plotly_layout(fig, height, legend=False)
