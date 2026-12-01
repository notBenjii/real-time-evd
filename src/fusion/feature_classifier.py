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


def rule_applies(rule: dict[str, Any], cand: BeaconCandidate, frame_h: int) -> bool:
    """Reguła działa, gdy WSZYSTKIE jej warunki są spełnione. Brak potrzebnej cechy = nie działa."""
    f = cand.features
    y_frac = cand.box.center[1] / frame_h
    checks = {
        "color": lambda v: f.color is not None and f.color in v,
        "frequency_hz": lambda v: f.frequency_hz is not None and in_range(f.frequency_hz, v),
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
    """Zwraca score 0–1 dla kandydata. Strefę wyznacza `Thresholds`."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.mode = params["mode"]
        self.rules = params.get("rules") or []
        if self.mode != "rules":
            raise NotImplementedError("feature_classifier.mode='model' zostanie dodany w etapie 13; "
                                      "na razie ustaw mode: rules")

    def score(self, cand: BeaconCandidate, frame_h: int) -> float:
        """Score części A skorygowany regułami, przycięty do 0–1."""
        score = float(cand.score)
        for rule in self.rules:
            if rule_applies(rule, cand, frame_h):
                score *= rule["factor"]
        return min(1.0, max(0.0, score))


def thresholds_from_config(params: dict[str, Any], audio_cfg: dict[str, Any] | None = None,
                           siren_prob: float | None = None) -> Thresholds:
    """Progi low/high; gdy audio słyszy syrenę – obniżone (dźwięk nigdy sam nie włącza alarmu)."""
    low, high = params["low"], params["high"]
    if audio_cfg and siren_prob is not None and siren_prob >= audio_cfg["siren_threshold"]:
        low, high = low - audio_cfg["low_delta"], high - audio_cfg["high_delta"]
    return Thresholds(max(0.0, low), max(low, high))
