"""Dwa niezależne modele (vehicle_model + lightbar_model): osobne klasy, progi, wycinki i tryby.

Drugi model to ten sam plik COCO z klasą 0 (person) nazwaną „lightbar” – sprawdzamy mechanikę,
nie jakość. Pomijane, gdy brak modelu lub zdjęcia testowego.
"""
from pathlib import Path

import cv2
import pytest

from src.config import load_config, merge_overrides, resolve_path
from src.inference.vehicle_detector import VehicleDetector
from src.types import Box

# Mechanikę sprawdzamy na zapasowym modelu COCO – niezależnie od tego, co jest domyślnie w config.yaml.
COCO = "models/yolo11n_coco_openvino/yolo11n.xml"
CFG = merge_overrides(load_config(), {
    "detector.models.vehicle_model.model_xml": COCO,
    "detector.models.vehicle_model.num_model_classes": 80,
    "detector.models.vehicle_model.names": {2: "car", 5: "bus", 7: "truck", 9: "traffic_light"},
    "detector.models.lightbar_model.enabled": False})
IMAGE = next(Path(resolve_path(".venv")).glob("lib/python3*/site-packages/ultralytics/assets/bus.jpg"), None)
pytestmark = pytest.mark.skipif(not resolve_path(COCO).exists() or IMAGE is None, reason="brak modelu/zdjęcia")


def two_models(**lightbar):
    return merge_overrides(CFG, {"detector.models.lightbar_model": {
        **CFG["detector"]["models"]["lightbar_model"], "enabled": True, "model_xml": COCO,
        "num_model_classes": 80, "names": {0: "lightbar"}, **lightbar}})


def test_lightbar_model_runs_only_on_roi():
    detector = VehicleDetector(two_models())
    frame = cv2.imread(str(IMAGE))
    assert {d.class_name for d in detector.detect(frame)} == {"bus"}           # pełna klatka: tylko vehicle
    detector.detect_roi(frame, Box(380, 230, 420, 250))                        # „kogut” na dachu autobusu
    vehicle, lightbar = detector.models
    assert {size for size, _ in lightbar._queues} == {384}                     # tylko ROI, własny imgsz
    assert {size for size, _ in vehicle._queues} == {640, 320}
    assert set(detector.describe()) == {"vehicle_model", "lightbar_model"}


def test_models_have_independent_rois_and_thresholds():
    detector = VehicleDetector(two_models(conf_threshold=0.99))
    vehicle, lightbar = detector.models
    beacon = Box(380, 230, 420, 250)
    assert lightbar.roi_for(beacon, 810, 1080).area < vehicle.roi_for(beacon, 810, 1080).area
    frame = cv2.imread(str(IMAGE))
    assert all(d.class_name != "lightbar" for d in detector.detect_roi(frame, beacon))   # próg 0.99


def test_wrong_class_count_is_clear_error():
    bad = merge_overrides(CFG, {"detector.models.vehicle_model.num_model_classes": 1})
    with pytest.raises(ValueError, match="num_model_classes"):
        VehicleDetector(bad)


def test_no_enabled_model_is_error():
    with pytest.raises(ValueError, match="Żaden model"):
        VehicleDetector(merge_overrides(CFG, {"detector.models.vehicle_model.enabled": False}))
