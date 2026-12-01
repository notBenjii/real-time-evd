"""Nieprawdopodobne ramki (ściana, droga, maska własnego auta) odrzucane na wyjściu detektora."""
import numpy as np
import pytest

from src.config import load_config
from src.inference.vehicle_detector import VehicleDetector, plausible
from src.types import Box, VehicleDetection

W, H = 1920, 1080
LIMITS = load_config()["detector"]["max_box"]


def det(*box, name="car"):
    return VehicleDetection(Box(*box), name, 0.8)


@pytest.mark.parametrize("box", [
    (754.5, 0.0, 1920.0, 1080.0),       # lIIDIowmP3g 0:32.8 – ściana budynku, cała wysokość kadru
    (292.3, 335.8, 1914.5, 1053.8),     # lIIDIowmP3g 2:36.9 – droga + maska własnego auta
])
def test_giant_boxes_from_recording_rejected(box):
    assert not plausible(det(*box), W, H, LIMITS)


@pytest.mark.parametrize("box", [
    (1020, 360, 1080, 415),             # daleka karetka
    (600, 300, 1300, 850),              # karetka tuż przed nami (~19% kadru)
    (1600, 140, 1800, 262, ),           # kogut (lightbar)
])
def test_real_vehicles_and_lightbars_kept(box):
    assert plausible(det(*box), W, H, LIMITS)


def test_collect_filters_and_counts_rejected():
    """_collect odrzuca ramkę na pół kadru, zostawia zwykłe auto, liczy odrzucone."""
    class FakeModel:
        def collect(self, count, imgsz, kind):
            return [None] * count

        def to_detections(self, out, lb, region):
            return [det(292, 336, 1914, 1054), det(1020, 360, 1080, 415)]

    detector = VehicleDetector.__new__(VehicleDetector)
    detector.box_limits, detector.rejected_boxes = LIMITS, 0
    prepared = [(FakeModel(), 640, [Box(0, 0, W, H)], [None], (H, W))]
    (kept,) = detector._collect(prepared, 1, "full")
    assert [d.box.to_list() for d in kept] == [[1020, 360, 1080, 415]] and detector.rejected_boxes == 1
