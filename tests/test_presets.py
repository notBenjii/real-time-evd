"""Presety uruchomienia (config.yaml -> presets) i cache skompilowanych modeli."""
import pytest

from src.config import PRESET_ENV, load_config


def test_demo_preset_moves_networks_to_gpu(monkeypatch):
    monkeypatch.delenv(PRESET_ENV, raising=False)       # conftest.py ustawia preset `mechanika`
    cfg = load_config(preset="demo")
    models = cfg["detector"]["models"]
    assert cfg["active_preset"] == "demo"
    assert models["car_model"]["device_full"] == "GPU" and models["lightbar_model"]["device"] == "GPU"
    # vehicle_model nie zmienia wyniku przy obecnych rolach (box_2d z COCO) – na pokazie wyłączony
    assert models["vehicle_model"]["enabled"] is False
    assert cfg["full_frame"]["async_inference"] is False      # tryb powtarzalny: decyzje jak na Macu
    assert load_config()["active_preset"] is None


def test_preset_from_environment_and_unknown_name(monkeypatch):
    monkeypatch.setenv(PRESET_ENV, "demo")
    assert load_config()["active_preset"] == "demo"
    with pytest.raises(KeyError, match="Nieznany preset"):
        load_config(preset="nie_ma")


def test_detect_rois_runs_only_selected_models():
    from src.inference.vehicle_detector import VehicleDetector
    detector = VehicleDetector.__new__(VehicleDetector)
    detector.models = [type("M", (), {"name": n, "cfg": {"imgsz_roi": 320, "roi": {}},
                                      "roi_for": lambda self, b, w, h: b})() for n in ("a", "b")]
    seen = []
    detector._run = lambda frame, jobs, count: seen.append([m.name for m, *_ in jobs]) or [[]]
    import numpy as np
    from src.types import Box
    detector.detect_rois(np.zeros((10, 10, 3), np.uint8), [Box(0, 0, 5, 5)], only={"b"})
    assert seen == [["b"]]
