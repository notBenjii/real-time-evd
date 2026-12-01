"""Klasyfikator cech kandydata: score -> strefa NO / UNSURE / YES.

Tryb "rules": score z części A mnożony przez czynniki reguł z config.yaml.
Tryb "model": regresja logistyczna wytrenowana na cechach kandydatów z oznaczonych nagrań
(scripts/collect_features.py -> scripts/train_feature_classifier.py), uruchamiana przez
OpenVINO (bez sklearn w runtime); score = p(kogut). Wektor cech: src/fusion/feature_vector.py.
Progi low/high i filtr LED/PWM działają w obu trybach.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.config import resolve_path
from src.fusion.feature_vector import FEATURE_NAMES, area_frac, feature_vector
from src.types import BeaconCandidate, Box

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
        self.led = params.get("led_filter") or {"enabled": False}
        if self.mode not in ("rules", "model"):
            raise ValueError(f"feature_classifier.mode='{self.mode}' – dozwolone: rules / model")
        self.model = LearnedModel(params["model_xml"], params.get("model_device", "CPU"))             if self.mode == "model" else None

    def usable_frequency(self, frequency_hz: float | None) -> float | None:
        """Częstotliwość, której można ufać przy danym FPS; inaczej None."""
        if frequency_hz is None or self.fps is None:
            return frequency_hz
        limit = self.fps / 4 if self.low_fps else self.fps / 2
        return frequency_hz if frequency_hz < limit else None

    def led_factor(self, cand: BeaconCandidate, vehicle_box: Box | None, lightbar_near: bool) -> float:
        """Filtr LED/PWM: mnożnik < 1, gdy plama wygląda na LED, a w pobliżu nie ma koguta."""
        cfg = self.led
        if not cfg["enabled"] or lightbar_near:
            return 1.0
        low = vehicle_box is not None and vehicle_box.height > 0 and \
            (cand.box.center[1] - vehicle_box.y_min) / vehicle_box.height >= cfg["low_in_vehicle_frac"]
        frequency = self.usable_frequency(cand.features.frequency_hz)
        fast = frequency is not None and frequency >= cfg["min_pwm_hz"]
        regularity = cand.features.flicker_score
        irregular = regularity is not None and regularity < cfg["max_regularity"]
        return cfg["factor"] if (low or fast or irregular) else 1.0

    def fired_rules(self, cand: BeaconCandidate, frame_h: int) -> list[str]:
        """Nazwy reguł, które zadziałały dla kandydata (do debug JSONL – wytłumaczalność)."""
        if self.model is not None:
            return ["model"]
        frequency = self.usable_frequency(cand.features.frequency_hz)
        return [rule.get("name", "?") for rule in self.rules if rule_applies(rule, cand, frame_h, frequency)]

    def score(self, cand: BeaconCandidate, frame_h: int) -> float:
        """Tryb rules: score części A skorygowany regułami; tryb model: p(kogut). Zawsze 0–1."""
        if self.model is not None:
            return self.model.probability(cand, frame_h)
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


class LearnedModel:
    """Wytrenowany klasyfikator cech (OpenVINO IR) – p(kogut) dla jednego kandydata."""

    def __init__(self, model_xml: str, device: str) -> None:
        import openvino as ov   # tylko w trybie model

        path = resolve_path(model_xml)
        if not path.exists():
            raise FileNotFoundError(f"Brak modelu klasyfikatora cech {path}: wytrenuj go "
                                    f"(scripts/train_feature_classifier.py) albo ustaw feature_classifier.mode: rules")
        meta_path = path.with_suffix(".json")
        names = json.loads(meta_path.read_text(encoding="utf-8"))["feature_names"] if meta_path.exists() else None
        if names is not None and names != FEATURE_NAMES:
            raise ValueError(f"{path}: model trenowano na innych cechach niż obecne (src/fusion/feature_vector.py)"
                             f" – wytrenuj go ponownie")
        # f32 wprost: na procesorach z bf16 (np. Xeon) OpenVINO domyślnie liczy w bf16, co przy
        # regresji logistycznej z dużymi wagami zmienia p(kogut). Model jest malutki – f32 nic nie kosztuje.
        self.request = ov.Core().compile_model(path, device, {"INFERENCE_PRECISION_HINT": "f32"})             .create_infer_request()
        log.info("Klasyfikator cech: %s na %s", path, device)

    def probability(self, cand: BeaconCandidate, frame_h: int) -> float:
        features = {**cand.features.to_dict(), "score_a": cand.score}
        area = area_frac(cand.features.blob_area, cand.box.area, frame_h)
        vector = feature_vector(features, cand.box.center[1] / frame_h, area)
        return float(self.request.infer({0: vector[None]})[0][0, 0])


def thresholds_from_config(params: dict[str, Any], audio_cfg: dict[str, Any] | None = None,
                           siren_prob: float | None = None) -> Thresholds:
    """Progi low/high; gdy audio słyszy syrenę – obniżone (dźwięk nigdy sam nie włącza alarmu)."""
    low, high = params["low"], params["high"]
    if audio_cfg and siren_prob is not None and siren_prob >= audio_cfg["siren_threshold"]:
        low, high = low - audio_cfg["low_delta"], high - audio_cfg["high_delta"]
    return Thresholds(max(0.0, low), max(low, high))
