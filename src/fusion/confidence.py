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
    lightbar_score: float | None = None   # pewność modelu koguta (gdy wykryty)


def product(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Iloczyn wyników + bonusy. Brak pojazdu = kara `fallback_confidence_mult`."""
    vehicle = parts.vehicle_score if parts.vehicle_score is not None else params["fallback_confidence_mult"]
    value = parts.feature_score * vehicle
    value += params["lightbar_bonus"] if parts.lightbar_found else 0.0
    value += params["audio_bonus"] if parts.siren_heard else 0.0
    return min(1.0, max(0.0, value))


def noisy_or(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Niezależne dowody się wzmacniają: 1 - (1-miganie)(1-pojazd)(1-kogut)(1-syrena).

    Iloczyn kilku wyników < 1 zawsze wychodzi mały, nawet gdy wszystkie mówią „karetka”
    (np. 0.34 x 0.5 = 0.17). Tu każdy dowód podnosi pewność; brak pojazdu = waga
    `fallback_confidence_mult` zamiast pewności YOLO, brak koguta / syreny = brak dowodu.
    """
    vehicle = parts.vehicle_score if parts.vehicle_score is not None else params["fallback_confidence_mult"]
    evidence = [parts.feature_score * params["noisy_or_weights"]["flicker"],
                vehicle * params["noisy_or_weights"]["vehicle"]]
    if parts.lightbar_found:
        evidence.append((parts.lightbar_score or 0.5) * params["noisy_or_weights"]["lightbar"])
    if parts.siren_heard:
        evidence.append(params["noisy_or_weights"]["siren"])
    miss = 1.0
    for e in evidence:
        miss *= 1.0 - min(1.0, max(0.0, e))
    return min(1.0, max(0.0, 1.0 - miss))


def feature_only(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Tylko wynik klasyfikatora cech (do porównań na prezentacji)."""
    return min(1.0, max(0.0, parts.feature_score))


FUNCTIONS: dict[str, Callable[[ConfidenceParts, dict[str, Any]], float]] = {
    "product": product,
    "noisy_or": noisy_or,
    "feature_only": feature_only,
}


def compute_confidence(parts: ConfidenceParts, params: dict[str, Any]) -> float:
    """Wywołuje funkcję wskazaną w configu."""
    name = params["function"]
    if name not in FUNCTIONS:
        raise KeyError(f"Nieznana funkcja confidence '{name}'. Dostępne: {sorted(FUNCTIONS)}")
    return FUNCTIONS[name](parts, params)
