"""Testy kaskady decyzyjnej i klasyfikatora cech."""
import pytest

from src.config import load_config, merge_overrides
from src.fusion.cascade import CascadeContext, Funnel, run_cascade
from src.fusion.feature_classifier import FeatureClassifier, Thresholds, Zone, thresholds_from_config
from src.fusion.match import ClassRoles
from src.types import BeaconCandidate, BeaconFeatures, Box, VehicleDetection

FRAME_W, FRAME_H = 640, 360
BEACON = Box(300, 100, 320, 108)
VEHICLE = VehicleDetection(Box(250, 100, 370, 200), "car", 0.9)


def make_ctx(**overrides):
    cfg = merge_overrides(load_config(), {"feature_classifier.rules": [], **overrides})
    return CascadeContext(FeatureClassifier(cfg["feature_classifier"]), ClassRoles(cfg["classes"]),
                          cfg, FRAME_W, FRAME_H)


def cand(score, track_id=1, box=BEACON, **features):
    return BeaconCandidate(0, box, score, track_id, BeaconFeatures(**features))


class FakeVerifier:
    """Udaje detektor; liczy wywołania, żeby sprawdzić, że NO nie uruchamia sieci."""

    def __init__(self, detections):
        self.detections, self.calls = detections, 0

    def __call__(self, cands):
        self.calls += 1
        return {c.track_id: self.detections for c in cands}


def run(cands, detections, **overrides):
    verifier, funnel = FakeVerifier(detections), Funnel()
    decisions = run_cascade(cands, Thresholds(0.3, 0.8), verifier, make_ctx(**overrides), funnel)
    return decisions, verifier, funnel


def test_no_zone_never_runs_detector():
    decisions, verifier, _ = run([cand(0.1)], [VEHICLE])
    assert not decisions[0].alarm and verifier.calls == 0


def test_unsure_alarm_only_with_vehicle():
    assert run([cand(0.5)], [VEHICLE])[0][0].alarm
    decision = run([cand(0.5)], [])[0][0]
    assert not decision.alarm and decision.zone == Zone.UNSURE


def test_yes_with_vehicle_uses_detector_box():
    d = run([cand(0.9)], [VEHICLE])[0][0]
    assert d.alarm and d.vehicle_detected and d.vehicle_box == VEHICLE.box
    assert d.lightbar_box == BEACON
    assert d.confidence == pytest.approx(0.9 * 0.9)


def test_yes_without_vehicle_fallback_or_veto():
    d = run([cand(0.9)], [])[0][0]
    assert d.alarm and not d.vehicle_detected
    assert not run([cand(0.9)], [], **{"cascade.veto_enabled": True})[0][0].alarm


def test_suppress_role_rejects():
    light = VehicleDetection(Box(295, 90, 325, 130), "traffic_light", 0.9)
    d = run([cand(0.9)], [VEHICLE, light])[0][0]
    assert not d.alarm and d.reason == "suppress"


def test_funnel_counts():
    _, _, funnel = run([cand(0.1, 1), cand(0.5, 2), cand(0.9, 3)], [VEHICLE])
    assert funnel.counts["1_kandydaci"] == 3
    assert funnel.counts["2_strefa_NO"] == 1
    assert funnel.counts["3_weryfikacja_YOLO"] == 2


def test_rules_turn_blinker_into_no():
    rule = {"name": "kierunkowskaz", "color": ["amber"], "frequency_hz": [1, 2.2],
            "min_y_frac": 0.55, "factor": 0.3}
    clf = FeatureClassifier({"mode": "rules", "rules": [rule]})
    low_amber = cand(0.9, box=Box(100, 300, 110, 310), color="amber", frequency_hz=1.5)
    assert clf.score(low_amber, FRAME_H) == pytest.approx(0.27)
    missing = cand(0.9, box=Box(100, 300, 110, 310), color="amber")   # brak frequency_hz
    assert clf.score(missing, FRAME_H) == pytest.approx(0.9)


def test_audio_lowers_thresholds_only():
    params, audio = {"low": 0.3, "high": 0.8}, {"siren_threshold": 0.5, "low_delta": 0.1, "high_delta": 0.15}
    assert thresholds_from_config(params, audio, 0.9) == Thresholds(pytest.approx(0.2), pytest.approx(0.65))
    assert thresholds_from_config(params, audio, 0.1) == Thresholds(0.3, 0.8)
