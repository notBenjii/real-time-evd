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
    d = run([cand(0.9)], [VEHICLE], **{"confidence.function": "product"})[0][0]
    assert d.alarm and d.vehicle_detected and d.vehicle_box == VEHICLE.box
    assert d.lightbar_box == BEACON
    assert d.confidence == pytest.approx(0.9 * 0.9)


def test_yes_without_vehicle_fallback_or_veto():
    d = run([cand(0.9)], [])[0][0]
    assert d.alarm and not d.vehicle_detected
    assert not run([cand(0.9)], [], **{"cascade.veto_enabled": True})[0][0].alarm


def test_default_config_requires_car_and_lightbar(monkeypatch):
    """Domyślnie (bez presetu `mechanika`): alarm tylko z autem pod plamą i wykrytym kogutem."""
    from src.config import PRESET_ENV
    monkeypatch.delenv(PRESET_ENV, raising=False)
    lightbar = VehicleDetection(Box(298, 98, 322, 110), "lightbar", 0.9)
    assert run([cand(0.9)], [VEHICLE, lightbar])[0][0].alarm                 # auto + kogut
    assert not run([cand(0.9)], [lightbar])[0][0].alarm                      # latarnia: kogut bez auta
    assert not run([cand(0.9)], [VEHICLE])[0][0].alarm                       # światło auta bez koguta


def test_lightbar_memory_on_track():
    """Kogut potwierdzony na torze „trzyma się” lightbar_hold_frames klatek, potem wygasa."""
    lightbar = VehicleDetection(Box(298, 98, 322, 110), "lightbar", 0.9)
    seen: dict[int, int] = {}
    ctx = lambda fid: make_ctx(**{"cascade.require_lightbar": True})            # noqa: E731
    def decide_at(fid, dets):
        c = ctx(fid); c.frame_id, c.lightbar_seen, c.lightbar_hold_frames = fid, seen, 10
        return run_cascade([cand(0.9)], Thresholds(0.3, 0.8), FakeVerifier(dets), c, Funnel())[0]
    assert decide_at(0, [VEHICLE, lightbar]).alarm                              # kogut widoczny
    assert decide_at(5, [VEHICLE]).alarm                                        # chwilowo nie: pamięć
    assert not decide_at(20, [VEHICLE]).alarm                                   # po 10 klatkach wygasło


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


def test_require_lightbar_variant():
    lightbar = VehicleDetection(Box(295, 98, 325, 110), "lightbar", 0.8)
    overrides = {"cascade.require_lightbar": True, "classes.roles.lightbar": ["lightbar"]}
    assert not run([cand(0.9)], [VEHICLE], **overrides)[0][0].alarm          # pojazd bez koguta
    d = run([cand(0.9)], [VEHICLE, lightbar], **overrides)[0][0]
    assert d.alarm and d.lightbar_box == lightbar.box
    _, verifier, _ = run([cand(0.9)], [VEHICLE], **{**overrides, "cascade.verify_yes": False})
    assert verifier.calls == 1                                              # YES też weryfikowany


def test_frequency_above_nyquist_is_ignored():
    rule = {"name": "kierunkowskaz", "color": ["amber"], "frequency_hz": [1, 20], "factor": 0.3}
    blinker = cand(0.9, color="amber", frequency_hz=14.0)
    assert FeatureClassifier({"mode": "rules", "rules": [rule]}, fps=60).score(blinker, FRAME_H) == \
        pytest.approx(0.27)
    assert FeatureClassifier({"mode": "rules", "rules": [rule]}, fps=25).score(blinker, FRAME_H) == \
        pytest.approx(0.9)                                   # 14 Hz >= 25/2 – niemierzalne


def test_low_fps_trusts_only_slow_frequencies_and_weights_regularity():
    rule = {"name": "kierunkowskaz", "color": ["amber"], "frequency_hz": [1, 2.2], "factor": 0.3}
    params = {"mode": "rules", "rules": [rule], "low_fps_regularity_weight": 0.5}
    clf = FeatureClassifier(params, fps=10, low_fps_threshold=20)
    slow = cand(0.8, color="amber", frequency_hz=1.5, flicker_score=0.2)     # 1.5 Hz < 10/4 – wiarygodne
    assert clf.score(slow, FRAME_H) == pytest.approx(0.8 * 0.3 * 0.6)       # reguła + kara za nieregularność
    fast = cand(0.8, color="amber", frequency_hz=3.0, flicker_score=1.0)     # 3 Hz >= 10/4 – pomijane
    assert clf.usable_frequency(3.0) is None and clf.score(fast, FRAME_H) == pytest.approx(0.8)


def test_led_filter_low_on_vehicle_without_lightbar():
    low_led = cand(0.9, box=Box(300, 170, 320, 178))                  # dolna część pojazdu (np. listwa LED)
    d = run([low_led], [VEHICLE])[0][0]
    assert not d.alarm and d.reason == "filtr LED/PWM"


def test_led_filter_irregular_and_fast():
    irregular = cand(0.9, flicker_score=0.1)
    assert run([irregular], [VEHICLE])[0][0].reason == "filtr LED/PWM"
    fast = cand(0.9, frequency_hz=12.0)                                 # bez FPS w klasyfikatorze – mierzalne
    assert run([fast], [VEHICLE])[0][0].reason == "filtr LED/PWM"
    assert run([cand(0.9, flicker_score=0.9, frequency_hz=4.0)], [VEHICLE])[0][0].alarm


def test_led_filter_skipped_when_lightbar_near():
    lightbar = VehicleDetection(Box(295, 98, 325, 110), "lightbar", 0.8)
    overrides = {"classes.roles.lightbar": ["lightbar"]}
    assert run([cand(0.9, flicker_score=0.1)], [VEHICLE, lightbar], **overrides)[0][0].alarm


@pytest.mark.parametrize("light_mode,expected", [("night", True), ("dusk", False), ("day", False), (None, True)])
def test_fallback_only_at_night(light_mode, expected):
    extra = {"light_mode": light_mode} if light_mode else {}
    night_only = {"cascade.fallback_box.only_in_light_modes": ["night"]}  # preset mechanika ma wszystkie tryby
    d = run([cand(0.9, extra=extra)], [], **night_only)[0][0]           # YES bez pojazdu
    assert d.alarm is expected and d.vehicle_detected is False
    if not expected:
        assert d.reason == "brak pojazdu (fallback niedozwolony)"
    assert run([cand(0.9, extra=extra)], [VEHICLE], **night_only)[0][0].alarm   # z pojazdem zawsze alarm


def test_noisy_or_confidence_combines_evidence():
    from src.fusion.confidence import ConfidenceParts, compute_confidence
    params = {**load_config()["confidence"], "function": "noisy_or"}
    weak = compute_confidence(ConfidenceParts(0.34, 0.5), params)
    strong = compute_confidence(ConfidenceParts(0.34, 0.5, lightbar_found=True, lightbar_score=0.8), params)
    product = compute_confidence(ConfidenceParts(0.34, 0.5, lightbar_found=True), {**params, "function": "product"})
    assert weak > 0.34 and strong > weak and strong > 0.85 > product        # kogut z modelu = wysoka pewność
    assert 0.0 <= compute_confidence(ConfidenceParts(1.0, 1.0, True, True, 1.0), params) <= 1.0
