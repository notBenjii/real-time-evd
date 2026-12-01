"""Frontend (Streamlit, lokalnie, offline): analiza nagrań i przegląd wyników w przeglądarce.

Uruchom z katalogu projektu:
  streamlit run app/streamlit_app.py
Potem: http://localhost:8501
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:                  # streamlit uruchamia skrypt z katalogu app/
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import theme  # noqa: E402
from app.analysis import render_analysis, render_history  # noqa: E402
from src.config import load_config  # noqa: E402

TABS = [":material/play_circle: Analiza", ":material/history: Wyniki"]


def main() -> None:
    st.set_page_config(page_title="EVD – pojazdy uprzywilejowane", page_icon=":material/emergency:",
                       layout="wide")
    theme.apply()
    theme.header("Wykrywanie aktywnych pojazdów uprzywilejowanych",
                 "Analiza nagrań z kamery samochodowej · inferencja lokalnie przez Intel OpenVINO")
    config = load_config()
    analysis, history = st.tabs(TABS)
    with analysis:
        render_analysis(config)
    with history:
        render_history(config)


main()
