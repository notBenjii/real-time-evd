"""Końcowy `confidence` alarmu – łatwo wymienialna funkcja.

Dodanie nowej: napisz funkcję (parts, params) -> float, dopisz do FUNCTIONS
i ustaw `confidence.function` w config.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ConfidenceParts:
    feature_score: float              # wynik klasyfikatora cech (0–1)
    vehicle_score: float | None       # pewność YOLO pojazdu; None = fallback bez pojazdu
    lightbar_found: bool = False      # czy wykryto klasę z roli lightbar
    siren_heard: bool = False         # czy audio słyszy syrenę


def product(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Iloczyn wyników + bonusy. Brak pojazdu = kara `fallback_confidence_mult`."""
    vehicle = parts.vehicle_score if parts.vehicle_score is not None else params["fallback_confidence_mult"]
    value = parts.feature_score * vehicle
    value += params["lightbar_bonus"] if parts.lightbar_found else 0.0
    value += params["audio_bonus"] if parts.siren_heard else 0.0
    return min(1.0, max(0.0, value))


def feature_only(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Tylko wynik klasyfikatora cech (do porównań na prezentacji)."""
    return min(1.0, max(0.0, parts.feature_score))


FUNCTIONS: dict[str, Callable[[ConfidenceParts, dict[str, Any]], float]] = {
    "product": product,
    "feature_only": feature_only,
}


def compute_confidence(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Wywołuje funkcję wskazaną w configu."""
    name = params["function"]
    if name not in FUNCTIONS:
        raise KeyError(f"Nieznana funkcja confidence '{name}'. Dostępne: {sorted(FUNCTIONS)}")
    return FUNCTIONS[name](parts, params)
