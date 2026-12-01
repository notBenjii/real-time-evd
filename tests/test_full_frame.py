"""Ścieżka „pojazd najpierw”: detekcja pełnoklatkowa, focus_rois, pomijanie detect_roi, debug JSONL."""
import json

import cv2
import numpy as np

from src.api import debug_record
from src.config import load_config, merge_overrides
from src.fusion.cascade import CascadeContext, Funnel, run_cascade
from src.fusion.feature_classifier import FeatureClassifier, Thresholds
from src.fusion.full_frame import FullFrameScout
from src.fusion.match import ClassRoles
from src.inference.roi_verifier import RoiVerifier
from src.interface.mock_beacon import MockBeaconSource
from src.types import BeaconCandidate, Box, FrameResult, VehicleDetection

FPS = 20
FRAME = np.zeros((360, 640, 3), np.uint8)
CAR = VehicleDetection(Box(250, 100, 370, 200), "car", 0.9)
ON_ROOF, FAR_AWAY = Box(300, 100, 320, 108), Box(20, 20, 30, 28)


class FakeDetector:
    """Udaje VehicleDetector: liczy wywołania pełnoklatkowe i ROI."""

    def __init__(self, full=(CAR,), roi=()):
        self.full, self.roi = list(full), list(roi)
        self.full_calls = self.roi_calls = 0

    def detect(self, frame):
        return self.collect_full(self.submit_full(frame))

    def submit_full(self, frame):
        self.full_calls += 1
        return list(self.full)

    def collect_full(self, job):
        return job

    def full_ready(self, job):
        return self.ready

    ready = True                                                  # wynik async gotowy od razu

    def detect_rois(self, frame, beacons, only=None):
        self.roi_calls += len(beacons)
        self.roi_only = only
        return [self.roi for _ in beacons]


def config(**overrides):
    return merge_overrides(load_config(), {"feature_classifier.rules": [], **overrides})


def scout_for(detector, **overrides):
    cfg = config(**overrides)
    return FullFrameScout(detector, cfg, ClassRoles(cfg["classes"]), FPS), cfg


def test_full_frame_runs_every_interval():
    detector = FakeDetector()
    scout, _ = scout_for(detector, **{"full_frame.interval_s": 0.25, "full_frame.async_inference": False})
    ran = [f for f in range(20) if scout.update(FRAME, f)]               # 20 FPS -> co 5 klatek
    assert ran == [0, 5, 10, 15] and detector.full_calls == 4


def test_async_result_arrives_next_frame_with_source_frame_id():
    detector = FakeDetector()
    scout, _ = scout_for(detector, **{"full_frame.interval_s": 0.25, "full_frame.async_inference": True})
    fresh = [f for f in range(12) if scout.update(FRAME, f)]
    assert fresh == [1, 6, 11] and detector.full_calls == 3
    assert scout.detected_at == 10                                       # wynik Z klatki 10


def test_async_does_not_wait_for_unfinished_result():
    detector = FakeDetector()
    detector.ready = False                                               # sieć wciąż liczy
    scout, _ = scout_for(detector, **{"full_frame.interval_s": 0.25, "full_frame.async_inference": True})
    fresh = [f for f in range(12) if scout.update(FRAME, f)]
    assert fresh == [5, 10]                                              # odbiór dopiero przy nowym żądaniu


def test_disabled_when_interval_zero():
    detector = FakeDetector()
    scout, _ = scout_for(detector, **{"full_frame.interval_s": 0})
    assert not any(scout.update(FRAME, f) for f in range(10)) and detector.full_calls == 0
    assert scout.focus_rois(5, 640, 360) == []


def test_focus_rois_are_vehicle_tops_and_expire():
    scout, cfg = scout_for(FakeDetector(), **{"full_frame.max_age_s": 0.5, "full_frame.async_inference": False})
    scout.update(FRAME, 0)
    (roi,) = scout.focus_rois(0, 640, 360)
    above = cfg["match"]["margin_above_frac"] * CAR.box.height
    assert roi.to_list() == [250, 100 - above, 370, 100 + 0.4 * CAR.box.height]
    assert scout.focus_rois(11, 640, 360) == []                  # po 0.5 s wynik nieważny


def test_roi_skipped_for_beacon_on_known_vehicle():
    detector = FakeDetector()
    scout, cfg = scout_for(detector, **{"detector.models.lightbar_model.enabled": False,
                                        "full_frame.async_inference": False})
    verifier = RoiVerifier(detector, cfg["detector"], FPS, scout)
    scout.update(FRAME, 0)
    verifier.set_frame(FRAME, 0)
    result = verifier([BeaconCandidate(0, ON_ROOF, 0.9, 1), BeaconCandidate(0, FAR_AWAY, 0.9, 2)])
    assert detector.roi_calls == 1                                # tylko kandydat poza pojazdem
    assert verifier.sources == {1: "full_frame", 2: "roi"} and result[1] == [CAR]


def test_known_vehicle_runs_only_roi_only_models():
    """Lightbar (tylko wycinki) liczy dalej, model pojazdów na wycinku jest pomijany."""
    lightbar = VehicleDetection(Box(298, 98, 322, 110), "lightbar", 0.8)
    detector = FakeDetector(roi=(lightbar,))
    scout, cfg = scout_for(detector, **{"detector.models.lightbar_model.enabled": True,
                                        "full_frame.async_inference": False})
    verifier = RoiVerifier(detector, cfg["detector"], FPS, scout)
    scout.update(FRAME, 0)
    verifier.set_frame(FRAME, 0)
    result = verifier([BeaconCandidate(0, ON_ROOF, 0.9, 1)])
    assert detector.roi_calls == 1 and detector.roi_only == {"lightbar_model"}
    assert verifier.sources == {1: "full_frame+roi"} and result[1] == [CAR, lightbar]


def test_cascade_alarm_from_full_frame_and_debug_record():
    detector = FakeDetector()
    scout, cfg = scout_for(detector, **{"detector.models.lightbar_model.enabled": False,
                                        "full_frame.async_inference": False})
    verifier = RoiVerifier(detector, cfg["detector"], FPS, scout)
    scout.update(FRAME, 0)
    verifier.set_frame(FRAME, 0)
    ctx = CascadeContext(FeatureClassifier(cfg["feature_classifier"]), ClassRoles(cfg["classes"]), cfg, 640, 360)
    cand = BeaconCandidate(0, ON_ROOF, 0.5, 1, {"color": "blue", "frequency_hz": 4.0})
    (decision,) = run_cascade([cand], Thresholds(0.3, 0.8), verifier, ctx, Funnel())
    assert decision.alarm and decision.vehicle_detected and decision.yolo_source == "full_frame"
    record = debug_record(FrameResult(0, 0.0, scale=(2.0, 2.0), debug={"decisions": [decision]}))
    (row,) = record["candidates"]
    assert row["zone"] == "UNSURE" and row["yolo"] == "full_frame" and row["box"] == [600, 200, 640, 216]
    assert row["features"]["color"] == "blue"
    json.dumps(record)                                            # musi się dać zapisać


def test_fired_rules_listed():
    cfg = load_config()
    classifier = FeatureClassifier(cfg["feature_classifier"])
    blinker = BeaconCandidate(0, Box(10, 300, 20, 310), 0.9, 1, {"color": "amber", "frequency_hz": 1.5})
    assert "kierunkowskaz" in classifier.fired_rules(blinker, 360)


def test_mock_beacon_more_sensitive_in_focus_rois():
    """Przygaszona plama (V=170 < min_value=200) widoczna tylko w focus_rois."""
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[102:112, 300:330] = (170, 40, 0)                        # ciemnoniebieska (BGR), V = 170
    source = MockBeaconSource(config())
    source.configure(FPS, None)
    source._scale_to(360)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    assert source._find_blobs(hsv) == []
    source.set_focus_rois([Box(250, 75, 370, 140)])
    assert len(source._find_blobs(hsv)) == 1
