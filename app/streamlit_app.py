"""Frontend (Streamlit, lokalnie, offline): podgląd i wyniki w przeglądarce.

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

from app.analysis import render_analysis  # noqa: E402
from src.config import load_config  # noqa: E402


def render_labeling() -> None:
    st.info("Zakładka „Oznaczanie” (przedziały aktywnego koguta, pierwszy błysk, kategoria → labels/) "
            "– w przygotowaniu. Format pliku: src/eval/kpi.py.")


def main() -> None:
    st.set_page_config(page_title="real-time-evd", page_icon="🚨", layout="wide")
    st.title("Wykrywanie aktywnych pojazdów uprzywilejowanych")
    config = load_config()
    analysis, labeling = st.tabs(["Analiza", "Oznaczanie"])
    with analysis:
        render_analysis(config)
    with labeling:
        render_labeling()


main()
