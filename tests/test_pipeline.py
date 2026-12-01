"""Test end-to-end na syntetycznym filmie (pomijany, gdy brak modelu w models/)."""
import json

import pytest

from scripts.make_synthetic_video import make_synthetic_video
from src.config import load_config, merge_overrides, resolve_path
from src.pipeline.run_video import process_video

# Test naszej kaskady i pętli – na atrapie części A (przewidywalne zachowanie).
CFG = merge_overrides(load_config(), {"beacon.source": "src.interface.mock_beacon:MockBeaconSource"})
pytestmark = pytest.mark.skipif(not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(),
                                reason="brak modelu – uruchom python -m src.train.export")


def test_synthetic_video_end_to_end(tmp_path):
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=6, fps=30, beacon_start_s=2, beacon_end_s=5)
    summary = process_video(video, CFG, output_dir=tmp_path / "out")
    rows = [json.loads(line) for line in summary.jsonl_path.read_text().splitlines()]
    assert len(rows) == 180 and summary.video_path.stat().st_size > 0
    active = [r["timestamp_s"] for r in rows if r["emergency_active"]]
    assert 2.0 <= active[0] <= 2.5, "alarm najpóźniej 0.5 s po pierwszym błysku"
    assert all(t < 5.0 + CFG["temporal"]["off_delay_s"] + 0.1 for t in active)
    assert all(r["vehicles"] == [] for r in rows if not r["emergency_active"])


def test_night_synthetic_alarms_with_default_config(tmp_path):
    """DOMYŚLNY config (część A = Pre-AI, fallback tylko w nocy): nocny film musi dać alarm.

    Pilnuje regresji typu „część A przestała zgłaszać koguty” albo „kaskada wszystko odrzuca”.
    """
    video = make_synthetic_video(tmp_path / "n.mp4", seconds=6, fps=30, beacon_start_s=2, beacon_end_s=5,
                                 night=True)
    summary = process_video(video, load_config(), output_dir=tmp_path / "out",
                            overrides={"output.write_video": False})
    rows = [json.loads(line) for line in summary.jsonl_path.read_text().splitlines()]
    active = [r["timestamp_s"] for r in rows if r["emergency_active"]]
    assert active, "brak alarmu na nocnym filmie przy domyślnym configu"
    assert 2.0 <= active[0] <= 3.2 and active[-1] < 5.0 + load_config()["temporal"]["off_delay_s"] + 0.2


def test_synthetic_video_size_option(tmp_path):
    import cv2
    video = make_synthetic_video(tmp_path / "big.mp4", seconds=0.2, fps=10, night=True, size=(1280, 720))
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (720, 1280)
