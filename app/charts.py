"""Wykresy frontendu (plotly). Kolory wg ról: seria = niebieski, alarm = czerwony „critical”,
oznaczenia = neutralna szarość. Jedna oś Y (0–1), legenda zawsze, tooltip wspólny dla osi czasu.
Tryb jasny/ciemny: motyw Streamlit (st.plotly_chart(..., theme="streamlit")).
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

SERIES = "#2a78d6"            # kategoria 1 (pewność)
CRITICAL = "#d03b3b"          # status critical (alarm) – zawsze z podpisem w legendzie
NEUTRAL = "rgba(128,128,128,0.25)"
FONT_SIZE = 13


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(size=FONT_SIZE),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return fig


def timeline_figure(frames: pd.DataFrame, labels: dict[str, Any] | None) -> go.Figure:
    """Pewność alarmu w czasie + przedziały alarmu systemu + (opcjonalnie) oznaczenia."""
    fig = go.Figure()
    t = frames["timestamp_s"]
    if labels:
        truth = [any(a <= x <= b for a, b in labels.get("active_intervals") or []) for x in t]
        fig.add_trace(go.Scatter(x=t, y=[1.0 if v else 0.0 for v in truth], name="oznaczenie: aktywny kogut",
                                 mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy", fillcolor=NEUTRAL,
                                 hovertemplate="oznaczenie: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=frames["emergency_active"].astype(float), name="alarm (emergency_active)",
                             mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy",
                             fillcolor="rgba(208,59,59,0.22)", hovertemplate="alarm: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=frames["confidence"], name="confidence", mode="lines",
                             line=dict(width=2, color=SERIES), hovertemplate="confidence: %{y:.2f}<extra></extra>"))
    if labels and labels.get("first_flash_s") is not None:
        fig.add_vline(x=labels["first_flash_s"], line=dict(width=1.5, dash="dash", color=CRITICAL),
                      annotation_text="pierwszy błysk", annotation_position="top left")
    fig.update_xaxes(title="czas filmu [s]", showgrid=False)
    fig.update_yaxes(title=None, range=[0, 1.05], gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_layout(hovermode="x unified")
    return _layout(fig, "Alarm i pewność w czasie", 320)


def funnel_figure(funnel: dict[str, int]) -> go.Figure:
    """Lejek kaskady: ile kandydatów/klatek przeszło przez każdy etap (poziome słupki)."""
    items = list(funnel.items())[::-1]               # pierwszy etap na górze
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker=dict(color=SERIES, cornerradius=4), text=[v for _, v in items],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_xaxes(showgrid=False, showticklabels=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.35)
    return _layout(fig, "Lejek kaskady", 40 + 28 * len(items))


def stages_figure(stage_ms: dict[str, float]) -> go.Figure:
    """Średni czas etapu na klatkę [ms]."""
    items = sorted(stage_ms.items(), key=lambda kv: kv[0], reverse=True)
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker=dict(color=SERIES, cornerradius=4), text=[f"{v:.2f} ms" for _, v in items],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.3f} ms/klatkę<extra></extra>"))
    fig.update_xaxes(title="ms na klatkę", showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.35)
    return _layout(fig, "Czas etapów (średnio na klatkę)", 40 + 28 * len(items))
