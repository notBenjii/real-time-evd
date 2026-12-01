"""Cechy kandydata -> wektor liczb dla klasyfikatora cech (tryb `feature_classifier.mode: model`).

JEDNO miejsce definicji wektora – używają go: scripts/collect_features.py (dane), scripts/
train_feature_classifier.py (trening) i FeatureClassifier w runtime. Dzięki temu model widzi
w runtime dokładnie te same liczby co przy treningu.

Brakująca cecha (None, część A jej nie podała) -> wartość 0 + flaga `<cecha>_missing` = 1,
więc model uczy się też, ile wart jest brak cechy. Pozycja i wielkość są niezależne od
rozdzielczości: y_frac (0 = góra klatki) i log10(pole / wysokość²).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

NUMERIC = {                     # cecha -> (min, max) przycięcie wartości (odstające nie psują modelu)
    "score_a": (0.0, 1.0),      # score od części A
    "flicker_score": (0.0, 1.0),
    "frequency_hz": (0.0, 20.0),
    "brightness": (0.0, 1.0),
    "duration_s": (0.0, 10.0),
}
COLORS = ("red", "blue", "amber", "white", "other")
MIN_AREA_FRAC = 1e-7            # dolna granica pola (log z zera)

FEATURE_NAMES: list[str] = (
    [name for name in NUMERIC] + [f"{name}_missing" for name in NUMERIC] +
    ["y_frac", "log_area_frac"] + [f"color_{c}" for c in COLORS] + ["color_missing"]
)


def area_frac(blob_area: float | None, box_area: float, frame_h: float) -> float:
    """Pole plamy / wysokość klatki² (blob_area od części A, a gdy brak – pole ramki)."""
    area = blob_area if blob_area is not None else box_area
    return max(MIN_AREA_FRAC, float(area) / max(float(frame_h), 1.0) ** 2)


def feature_vector(features: dict[str, Any], y_frac: float, area: float) -> np.ndarray:
    """Wektor float32 w kolejności FEATURE_NAMES. `features` = cechy (klucze jak w BeaconFeatures)
    + "score_a" (score od części A); `area` = wynik area_frac()."""
    values, missing = [], []
    for name, (low, high) in NUMERIC.items():
        value = features.get(name)
        missing.append(1.0 if value is None else 0.0)
        values.append(0.0 if value is None else float(np.clip(float(value), low, high)))
    color = features.get("color")
    colors = [1.0 if color == c or (c == "other" and color is not None and color not in COLORS) else 0.0
              for c in COLORS]
    vector = values + missing + [float(np.clip(y_frac, 0.0, 1.0)), math.log10(area)] + colors + \
        [1.0 if color is None else 0.0]
    return np.asarray(vector, np.float32)
