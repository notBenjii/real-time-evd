"""Wykresy frontendu (plotly) w systemie wizualnym aplikacji (app/theme.py).

Kolory wg ról: seria danych = Accent, alarm = Error (zawsze z podpisem w legendzie), oznaczenia =
neutralna szarość. Jedna oś Y (0–1), legenda zawsze, tooltip wspólny dla osi czasu. Tło przezroczyste –
wykres leży na karcie (st.container(border=True)). Etykiety etapów bez technicznych prefiksów.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app import theme

FONT = "system-ui, 'Segoe UI', Ubuntu, Roboto, 'Helvetica Neue', Arial, sans-serif"   # jak w config.toml
NEUTRAL = "rgba(71, 85, 105, 0.18)"          # TEXT_MUTED, przezroczysty – oznaczenia
ALARM_FILL = "rgba(185, 28, 28, 0.16)"       # ERROR, przezroczysty – obszar alarmu
GRID = "rgba(71, 85, 105, 0.12)"


LABELS = {   # klucze lejka i etapów (ASCII w stats.json) -> czytelne nazwy z polskimi znakami
    "0_klatki": "Klatki", "0_klatki_bez_kandydatow": "Klatki bez kandydatów",
    "0b_kandydaci_w_masce": "Kandydaci w masce statycznej", "0c_detekcje_pelnoklatkowe": "Detekcje pełnej klatki",
    "1_kandydaci": "Kandydaci z części A", "2_strefa_NO": "Strefa: odrzucone", "2_strefa_UNSURE": "Strefa: niepewne",
    "2_strefa_YES": "Strefa: pewne", "3_weryfikacja_YOLO": "Weryfikacja YOLO", "4_filtr_LED_PWM": "Filtr LED / PWM",
    "4_wygaszone_suppress": "Wygaszone (sygnalizacja)", "5_alarm_fallback": "Alarm bez wykrytego pojazdu",
    "5_alarm_z_pojazdem": "Alarm z pojazdem", "6_klatki_z_alarmem": "Klatki z alarmem",
    "7_klatki_alarm_wycofany_przez_VLM": "Alarm wycofany przez VLM",
    "0a_dekodowanie": "Dekodowanie", "0b_skalowanie": "Skalowanie", "1_beacon": "Część A (miganie)",
    "1b_maska_statyczna": "Maska statyczna", "1c_yolo_pelna_klatka": "YOLO – pełna klatka", "2_tracking": "Śledzenie",
    "3_kaskada_z_yolo": "Kaskada (z YOLO)", "3a_w_tym_yolo": "w tym YOLO", "4_wygladzanie": "Wygładzanie w czasie",
    "4b_weryfikator_vlm": "Weryfikator VLM", "5a_jsonl": "Zapis JSONL", "5b_rysowanie": "Rysowanie adnotacji",
    "5c_kodowanie_wideo": "Zapis wideo",
}


def pretty(key: str) -> str:
    """Czytelna etykieta: ze słownika LABELS, a dla nowych kluczy – bez prefiksu i podkreśleń."""
    if key in LABELS:
        return LABELS[key]
    text = re.sub(r"^\d+[a-z]?_", "", key).replace("_", " ")
    text = re.sub(r"\byolo\b", "YOLO", text, flags=re.IGNORECASE)
    return text[:1].upper() + text[1:]


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15, color=theme.TEXT, family=FONT)),
                      height=height, margin=dict(l=8, r=16, t=48, b=8),
                      font=dict(size=13, color=theme.TEXT_MUTED, family=FONT),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return fig


def timeline_figure(frames: pd.DataFrame, labels: dict[str, Any] | None) -> go.Figure:
    """Pewność alarmu w czasie + przedziały alarmu systemu + (opcjonalnie) oznaczenia."""
    fig = go.Figure()
    t = frames["timestamp_s"]
    if labels:
        truth = [any(a <= x <= b for a, b in labels.get("active_intervals") or []) for x in t]
        fig.add_trace(go.Scatter(x=t, y=[1.0 if v else 0.0 for v in truth], name="Oznaczenie: aktywny kogut",
                                 mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy", fillcolor=NEUTRAL,
                                 hovertemplate="oznaczenie: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=frames["emergency_active"].astype(float), name="Alarm",
                             mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy",
                             fillcolor=ALARM_FILL, hovertemplate="alarm: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=frames["confidence"], name="Pewność", mode="lines",
                             line=dict(width=2, color=theme.ACCENT),
                             hovertemplate="pewność: %{y:.2f}<extra></extra>"))
    if labels and labels.get("first_flash_s") is not None:
        fig.add_vline(x=labels["first_flash_s"], line=dict(width=1.5, dash="dash", color=theme.ERROR),
                      annotation_text="Pierwszy błysk", annotation_position="top left")
    fig.update_xaxes(title="Czas nagrania [s]", showgrid=False)
    fig.update_yaxes(title=None, range=[0, 1.05], gridcolor=GRID, zeroline=False)
    fig.update_layout(hovermode="x unified")
    return _layout(fig, "Alarm i pewność w czasie", 320)


def _bars(items: list[tuple[str, float]], text: list[str], hover: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[pretty(k) for k, _ in items], orientation="h",
                           marker=dict(color=theme.ACCENT, cornerradius=4), text=text,
                           textposition="outside", cliponaxis=False, hovertemplate=hover))
    fig.update_xaxes(showgrid=False, showticklabels=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.4)
    return _layout(fig, title, 48 + 28 * len(items))


def funnel_figure(funnel: dict[str, int]) -> go.Figure:
    """Lejek kaskady: ile kandydatów/klatek przeszło przez każdy etap (pierwszy etap na górze)."""
    items = list(funnel.items())[::-1]
    return _bars(items, [f"{v:,}".replace(",", " ") for _, v in items], "%{y}: %{x}<extra></extra>",
                 "Lejek kaskady")


def stages_figure(stage_ms: dict[str, float]) -> go.Figure:
    """Średni czas etapu na klatkę [ms]."""
    items = sorted(stage_ms.items(), key=lambda kv: kv[0], reverse=True)
    return _bars(items, [f"{v:.2f} ms" for _, v in items], "%{y}: %{x:.3f} ms na klatkę<extra></extra>",
                 "Czas etapów (średnio na klatkę)")
