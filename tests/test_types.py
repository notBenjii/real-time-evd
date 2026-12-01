"""Testy typów i configu."""
import pytest

from src.config import load_config, merge_overrides, seconds_to_frames
from src.types import BeaconCandidate, BeaconFeatures, Box, EmergencyVehicle, FrameResult


def test_box_iou_and_union():
    a, b = Box(0, 0, 10, 10), Box(5, 0, 15, 10)
    assert a.iou(b) == pytest.approx(50 / 150)
    assert a.union(b) == Box(0, 0, 15, 10)
    assert a.iou(Box(20, 20, 30, 30)) == 0.0


def test_box_conversions():
    assert Box.from_xywh(1, 2, 3, 4) == Box(1, 2, 4, 6)
    assert Box.from_center(5, 5, 4, 2) == Box(3, 4, 7, 6)
    assert Box.from_list([1, 2, 3, 4]).to_list() == [1.0, 2.0, 3.0, 4.0]


def test_box_expand_clip_shift():
    box = Box(10, 10, 20, 20).expand(left=1, right=1, up=0, down=2)
    assert box == Box(0, 10, 30, 40)
    assert Box(-5, -5, 50, 50).clip(40, 30) == Box(0, 0, 40, 30)
    assert Box(0, 0, 1, 1).shift(10, 20) == Box(10, 20, 11, 21)


def test_features_from_dict_tolerates_missing_and_keeps_unknown_as_extra():
    feats = BeaconFeatures.from_dict({"color": "blue", "crest_factor": 4.2})
    assert feats.color == "blue" and feats.frequency_hz is None
    assert feats.extra == {"crest_factor": 4.2}
    assert feats.get("crest_factor") == 4.2 and feats.get("color") == "blue" and feats.get("nope") is None
    assert feats.to_dict()["crest_factor"] == 4.2


def test_candidate_accepts_dict_features():
    cand = BeaconCandidate(frame_id=0, box=Box(0, 0, 1, 1), score=0.5, features={"brightness": 0.9})
    assert isinstance(cand.features, BeaconFeatures)
    assert cand.features.brightness == 0.9


def test_frame_result_schema():
    empty = FrameResult(3, 0.1).to_dict()
    assert empty == {"frame_id": 3, "timestamp_s": 0.1, "emergency_active": False, "vehicles": []}
    full = FrameResult(4, 0.13, [EmergencyVehicle(0.9, Box(0, 0, 10, 10), Box(2, 0, 8, 2))],
                       debug={"decisions": []}).to_dict()
    assert "debug" not in full
    assert full["emergency_active"] is True
    assert set(full["vehicles"][0]) == {"confidence", "box_2d", "lightbar_box_2d"}


@pytest.mark.parametrize("seconds,fps,expected", [(0.1, 30, 3), (0.1, 25, 3), (0.1, 60, 6),
                                                  (1.0, 30, 30), (0.0, 30, 1), (1 / 30, 30, 1)])
def test_seconds_to_frames(seconds, fps, expected):
    assert seconds_to_frames(seconds, fps) == expected


def test_config_loads_and_overrides():
    cfg = load_config()
    original = cfg["detector"]["models"]["vehicle_model"]["device"]
    new = merge_overrides(cfg, {"detector.models.vehicle_model.device": "XYZ"})
    assert new["detector"]["models"]["vehicle_model"]["device"] == "XYZ"
    assert cfg["detector"]["models"]["vehicle_model"]["device"] == original  # oryginał nienaruszony


def test_openvino_telemetry_disabled_on_import():
    import os

    import src  # noqa: F401
    assert os.environ["OPENVINO_TELEMETRY_OPTOUT"] == "1"


def test_frame_result_boxes_in_original_pixels():
    vehicle = EmergencyVehicle(0.9, Box(10, 20, 30, 40), Box(12, 20, 28, 24))
    row = FrameResult(0, 0.0, [vehicle], scale=(2.0, 2.0)).to_dict()
    assert row["vehicles"][0]["box_2d"] == [20.0, 40.0, 60.0, 80.0]
    assert row["vehicles"][0]["lightbar_box_2d"] == [24.0, 40.0, 56.0, 48.0]


@pytest.mark.parametrize("height,expected", [(1080, 15), (360, 5), (2160, 30)])
def test_px_scales_with_frame_height(height, expected):
    from src.config import px, px_area
    assert px(15, height) == pytest.approx(expected)
    assert px_area(270, height) == pytest.approx(270 * (height / 1080) ** 2)
