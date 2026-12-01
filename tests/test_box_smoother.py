"""Stabilne ramki pojazdów: EMA, preferencja ramki z YOLO, poprawka z pełnej klatki."""
import pytest

from src.fusion.box_smoother import VehicleSmoother
from src.types import Box, EmergencyVehicle, VehicleDetection

FPS = 30
PARAMS = {"enabled": True, "time_constant_s": 0.15, "match_iou": 0.3, "prefer_detected_s": 1.0,
          "full_frame_iou": 0.3}
LIGHT = Box(140, 95, 160, 105)


def vehicle(x=100, detected=True, conf=0.8, w=100):
    return EmergencyVehicle(conf, Box(x, 100, x + w, 180), LIGHT, track_id=None, detected=detected)


def test_jump_is_smoothed_and_converges():
    smoother = VehicleSmoother(PARAMS, FPS)
    smoother.update([vehicle(100)], 0)
    first = smoother.update([vehicle(120)], 1)[0].box
    assert 100 < first.x_min < 120                                     # nie skacze od razu
    for f in range(2, 40):
        box = smoother.update([vehicle(120)], f)[0].box
    assert box.x_min == pytest.approx(120, abs=0.5)                    # dochodzi do celu


def test_same_vehicle_keeps_id_and_new_one_gets_new_id():
    smoother = VehicleSmoother(PARAMS, FPS)
    a = smoother.update([vehicle(100)], 0)[0].track_id
    assert smoother.update([vehicle(105)], 1)[0].track_id == a
    far = EmergencyVehicle(0.8, Box(500, 100, 600, 180), Box(540, 95, 560, 105))
    assert smoother.update([far], 2)[0].track_id != a


def test_fallback_does_not_override_recent_detection():
    smoother = VehicleSmoother(PARAMS, FPS)
    smoother.update([vehicle(100, w=100)], 0)
    fallback = EmergencyVehicle(0.5, Box(120, 95, 180, 150), LIGHT, detected=False)   # kogut w ramce
    box = smoother.update([fallback], 1)[0].box
    assert box == Box(100, 100, 200, 180)
    later = smoother.update([fallback], 1 + 2 * FPS)[0].box                          # po 2 s już wolno
    assert later != Box(100, 100, 200, 180)


def test_full_frame_detection_refreshes_position():
    smoother = VehicleSmoother({**PARAMS, "time_constant_s": 0}, FPS)               # bez EMA
    fresh = [VehicleDetection(Box(110, 100, 210, 180), "car", 0.9)]
    assert smoother.update([vehicle(100)], 0, fresh)[0].box == fresh[0].box


def test_disabled_passes_through():
    smoother = VehicleSmoother({**PARAMS, "enabled": False}, FPS)
    v = vehicle(100)
    assert smoother.update([v], 0) == [v]
