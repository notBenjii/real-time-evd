"""System wizualny frontendu: paleta, typografia, odstępy i wspólne komponenty.

Większość wyglądu ustawia motyw w .streamlit/config.toml (kolory, czcionka, zaokrąglenia) – tutaj
tylko to, czego motyw nie obejmuje, oraz kilka komponentów używanych na wszystkich ekranach, żeby
ekrany były spójne. Ikony wyłącznie z Material Symbols (wbudowane w Streamlit, działają offline):
`:material/nazwa:`. Żadnych emoji ani symboli Unicode zamiast ikon.
"""
from __future__ import annotations

from html import escape

import streamlit as st

# --- Paleta (te same wartości co w .streamlit/config.toml) -------------------------------------
PRIMARY = "#0F2A4A"          # identyfikacja: znak, nagłówek
SECONDARY = "#475569"        # elementy pomocnicze
ACCENT = "#1D4ED8"           # najważniejsze akcje, seria danych
BACKGROUND = "#F6F7F9"
SURFACE = "#FFFFFF"
TEXT = "#0F172A"
TEXT_MUTED = "#475569"
BORDER = "#E2E8F0"
BORDER_INPUT = "#CBD5E1"     # pola formularzy – wyraźniejsza krawędź niż karty
SUCCESS, WARNING, ERROR, INFO = "#15803D", "#B45309", "#B91C1C", "#0369A1"

# --- Odstępy (wielokrotności 4 px) --------------------------------------------------------------
SPACE = {"xs": "4px", "sm": "8px", "md": "16px", "lg": "24px", "xl": "32px"}

_CSS = f"""
<style>
  /* Bez elementów platformy Streamlit (Deploy, stopka) – to nie jest część produktu */
  [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], footer {{ display: none; }}
  /* Nagłówek z identyfikacją */
  .evd-header {{ display: flex; align-items: center; gap: {SPACE["md"]}; margin-bottom: {SPACE["sm"]}; }}
  .evd-mark {{ width: 40px; height: 40px; border-radius: 10px; background: {PRIMARY}; color: {SURFACE};
              display: flex; align-items: center; justify-content: center; font-weight: 700;
              font-size: 0.875rem; letter-spacing: 0.02em; }}
  .evd-title {{ font-size: 1.375rem; font-weight: 600; color: {PRIMARY}; line-height: 1.3; margin: 0; }}
  .evd-subtitle {{ font-size: 0.875rem; color: {TEXT_MUTED}; margin: 2px 0 0 0; line-height: 1.4; }}
  /* Etykieta sekcji w panelu bocznym */
  .evd-section {{ font-size: 0.8125rem; font-weight: 600; color: {TEXT_MUTED}; margin: {SPACE["md"]} 0 {SPACE["xs"]} 0; }}
  /* Pola formularzy: krawędź widoczna (kontrast obramowania kart jest celowo niski) */
  [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
      border-color: {BORDER_INPUT} !important; }}
  /* Lista „etykieta – wartość” w kartach szczegółów */
  .evd-kv {{ display: grid; grid-template-columns: max-content 1fr; gap: {SPACE["xs"]} {SPACE["md"]};
             font-size: 0.875rem; margin: 0; }}
  .evd-kv dt {{ color: {TEXT_MUTED}; }}
  .evd-kv dd {{ margin: 0; color: {TEXT}; font-variant-numeric: tabular-nums; }}
</style>
"""


def apply() -> None:
    """Wstrzykuje style uzupełniające motyw (raz na przebieg skryptu)."""
    st.html(_CSS)


def header(title: str, subtitle: str) -> None:
    """Nagłówek aplikacji: znak, nazwa produktu, jedno zdanie opisu."""
    st.html(f'<div class="evd-header"><div class="evd-mark">EVD</div>'
            f'<div><p class="evd-title">{title}</p><p class="evd-subtitle">{subtitle}</p></div></div>')


def sidebar_section(title: str) -> None:
    """Etykieta grupy ustawień w panelu bocznym."""
    st.sidebar.html(f'<p class="evd-section">{title}</p>')


def key_values(items: dict[str, object]) -> None:
    """Szczegóły jako lista „etykieta – wartość” (zamiast surowego JSON-a)."""
    rows = "".join(f"<dt>{escape(str(k))}</dt><dd>{escape(str(v))}</dd>"
                   for k, v in items.items() if v not in (None, ""))
    st.html(f'<dl class="evd-kv">{rows}</dl>')


def empty_state(icon: str, title: str, hint: str) -> None:
    """Pusty stan: ikona, jedno zdanie, co zrobić dalej."""
    with st.container(border=True):
        st.markdown(f"**:material/{icon}: {title}**")
        st.caption(hint)
