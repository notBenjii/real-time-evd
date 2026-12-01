"""Klasyfikator cech kandydata: score -> strefa NO / UNSURE / YES.

Tryb "rules": score z części A mnożony przez czynniki reguł z config.yaml.
Tryb "model": mały model (LogisticRegression -> ONNX -> OpenVINO), dodawany w etapie 13.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.types import BeaconCandidate

log = logging.getLogger(__name__)


class Zone(str, Enum):
    NO = "NO"            # na pewno nie kogut – odrzucamy bez sieci neuronowej
    UNSURE = "UNSURE"    # nie wiadomo – rozstrzyga detektor pojazdów
    YES = "YES"          # prawie na pewno kogut – detektor tylko dokłada box_2d


@dataclass
class Thresholds:
    low: float
    high: float

    def zone(self, score: float) -> Zone:
        if score < self.low:
            return Zone.NO
        return Zone.YES if score >= self.high else Zone.UNSURE


def in_range(value: float, bounds: list[float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def rule_applies(rule: dict[str, Any], cand: BeaconCandidate, frame_h: int,
                 frequency_hz: float | None = None) -> bool:
    """Reguła działa, gdy WSZYSTKIE jej warunki są spełnione. Brak potrzebnej cechy = nie działa.

    `frequency_hz` = częstotliwość już sprawdzona pod kątem FPS (None = niewiarygodna).
    """
    f = cand.features
    y_frac = cand.box.center[1] / frame_h
    checks = {
        "color": lambda v: f.color is not None and f.color in v,
        "frequency_hz": lambda v: frequency_hz is not None and in_range(frequency_hz, v),
        "min_flicker_score": lambda v: f.flicker_score is not None and f.flicker_score >= v,
        "max_flicker_score": lambda v: f.flicker_score is not None and f.flicker_score <= v,
        "min_brightness": lambda v: f.brightness is not None and f.brightness >= v,
        "min_duration_s": lambda v: f.duration_s is not None and f.duration_s >= v,
        "min_y_frac": lambda v: y_frac >= v,
        "max_y_frac": lambda v: y_frac <= v,
    }
    conditions = {k: v for k, v in rule.items() if k not in ("name", "factor")}
    unknown = set(conditions) - set(checks)
    if unknown:
        raise KeyError(f"Reguła '{rule.get('name')}' ma nieznane warunki: {sorted(unknown)}")
    return all(checks[key](value) for key, value in conditions.items())


class FeatureClassifier:
    """Zwraca score 0–1 dla kandydata. Strefę wyznacza `Thresholds`.

    Ograniczenia FPS: częstotliwość >= FPS/2 nie da się zmierzyć (Nyquist) -> traktowana jak brak.
    Przy FPS < low_fps_threshold ufamy tylko częstotliwościom < FPS/4 (zapas), a dodatkową wagę
    ma regularność zapaleń (`flicker_score`).
    """

    def __init__(self, params: dict[str, Any], fps: float | None = None,
                 low_fps_threshold: float = 0.0) -> None:
        self.mode = params["mode"]
        self.rules = params.get("rules") or []
        self.fps = fps
        self.low_fps = fps is not None and fps < low_fps_threshold
        self.regularity_weight = params.get("low_fps_regularity_weight", 0.0)
        if self.mode != "rules":
            raise NotImplementedError("feature_classifier.mode='model' będzie dodany później; "
                                      "na razie ustaw mode: rules")

    def usable_frequency(self, frequency_hz: float | None) -> float | None:
        """Częstotliwość, której można ufać przy danym FPS; inaczej None."""
        if frequency_hz is None or self.fps is None:
            return frequency_hz
        limit = self.fps / 4 if self.low_fps else self.fps / 2
        return frequency_hz if frequency_hz < limit else None

    def score(self, cand: BeaconCandidate, frame_h: int) -> float:
        """Score części A skorygowany regułami, przycięty do 0–1."""
        score = float(cand.score)
        frequency = self.usable_frequency(cand.features.frequency_hz)
        for rule in self.rules:
            if rule_applies(rule, cand, frame_h, frequency):
                score *= rule["factor"]
        regularity = cand.features.flicker_score
        if self.low_fps and regularity is not None:
            w = self.regularity_weight
            score *= (1.0 - w) + w * regularity
        return min(1.0, max(0.0, score))


def thresholds_from_config(params: dict[str, Any], audio_cfg: dict[str, Any] | None = None,
                           siren_prob: float | None = None) -> Thresholds:
    """Progi low/high; gdy audio słyszy syrenę – obniżone (dźwięk nigdy sam nie włącza alarmu)."""
    low, high = params["low"], params["high"]
    if audio_cfg and siren_prob is not None and siren_prob >= audio_cfg["siren_threshold"]:
        low, high = low - audio_cfg["low_delta"], high - audio_cfg["high_delta"]
    return Thresholds(max(0.0, low), max(low, high))
