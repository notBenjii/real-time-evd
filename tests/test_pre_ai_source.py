"""Adapter części A (Pre-AI) -> BeaconSource: konwersja torów, bez kopii i modyfikacji klatki, end-to-end."""
import json
from dataclasses import fields

import numpy as np
import pytest

from scripts.make_synthetic_video import BEACON_LEFT, BEACON_RIGHT, draw_frame, make_synthetic_video
from src.beacon_a.contracts import LightTrack
from src.config import load_config, merge_overrides, resolve_path
from src.interface.beacon_source import create_beacon_source
from src.interface.pre_ai_source import PreAIBeaconSource, _ArrayFrame, pre_ai_config, track_to_candidate

# Na filmie syntetycznym „pojazd” to szary prostokąt (YOLO go nie widzi) – alarm możliwy tylko
# z fallbackiem, więc dopuszczamy go w każdym trybie oświetlenia (testujemy integrację, nie politykę).
CFG = merge_overrides(load_config(), {"beacon.source": "src.interface.pre_ai_source:PreAIBeaconSource",
                                      "cascade.fallback_box.only_in_light_modes": ["night", "dusk", "day"]})


def light_track(**overrides):
    values = {f.name: 0.0 for f in fields(LightTrack)}
    values.update(track_id=7, color="blue", category="emergency_high", cx_norm=0.5, cy_norm=0.25,
                  w_norm=0.1, h_norm=0.05, hz=3.5, fft_hz=3.5, spectral_purity=0.8, halo_value=204.0, track_prob=0.9,
                  age_frames=15, is_multi_flash=False, is_paired_lightbar=True, is_reflection=False,
                  lightbar_group_id=1, hits=10, missed_frames=0, crest_factor=4.2)
    values.update(overrides)
    return LightTrack(**values)


def test_array_frame_is_zero_copy_and_reformats():
    frame = np.zeros((360, 640, 3), np.uint8)
    shim = _ArrayFrame(frame, 1.5)
    assert shim.to_ndarray(format="bgr24") is frame and shim.time == 1.5
    assert shim.reformat(320, 180, format="bgr24", interpolation="AREA").to_ndarray().shape == (180, 320, 3)


def test_config_threshold_and_overrides():
    cfg = pre_ai_config(merge_overrides(CFG, {"beacon_a.min_frame_prob": 0.3,
                                              "beacon_a.pre_ai_overrides": {"roi_y1": 0.8, "blue_hue": [100, 130]}}))
    assert cfg.prob_threshold == 0.3 and cfg.roi_y1 == 0.8 and cfg.blue_hue == (100, 130)
    with pytest.raises(KeyError, match="nie_ma"):
        pre_ai_config(merge_overrides(CFG, {"beacon_a.pre_ai_overrides": {"nie_ma": 1}}))


def test_config_uses_profile_from_config():
    cctv = pre_ai_config(merge_overrides(CFG, {"beacon_a.profile": "cctv"}))
    assert cctv.ego_motion is False and cctv.prob_threshold == CFG["beacon_a"]["min_frame_prob"]


def test_focus_rois_report_tracks_below_frame_threshold():
    from src.types import Box
    strict = merge_overrides(CFG, {"beacon_a.min_frame_prob": 0.99})     # pakiety praktycznie wyłączone
    plain, focused = PreAIBeaconSource(strict), PreAIBeaconSource(strict)
    for s in (plain, focused):
        s.configure(30.0, None)
    focused.set_focus_rois([Box(250, 120, 390, 200)])                     # dach pojazdu z syntetyku
    n_plain = n_focus = 0
    for i in range(150):
        frame = draw_frame(i / 30, 2.0, 5.0)
        n_plain += len(plain.get_candidates(frame, i, i / 30))
        n_focus += len(focused.get_candidates(frame, i, i / 30))
    assert n_focus > n_plain


def test_track_to_candidate():
    cand = track_to_candidate(light_track(), frame_id=3, w=640, h=360, fps=30.0, extra={"frame_probability": 0.95})
    assert cand.box.to_list() == [288.0, 81.0, 352.0, 99.0] and cand.track_id == 7 and cand.score == 0.9
    f = cand.features
    assert (f.color, f.frequency_hz, f.flicker_score, f.duration_s) == ("blue", 3.5, 0.8, 0.5)
    assert f.brightness == pytest.approx(0.8)
    assert f.extra["crest_factor"] == 4.2 and f.extra["is_paired_lightbar"] is True
    assert f.extra["frame_probability"] == 0.95 and "cx_norm" not in f.extra


def test_factory_and_candidates_on_synthetic_beacon():
    source = create_beacon_source(CFG)
    assert isinstance(source, PreAIBeaconSource)
    source.configure(30.0, None)
    found, untouched = [], True
    for i in range(150):
        frame = draw_frame(i / 30, 2.0, 5.0)
        checksum = frame.sum()
        cands = source.get_candidates(frame, i, i / 30)
        untouched &= frame.sum() == checksum
        found += [(i / 30, c) for c in cands]
    assert untouched                                             # Pre-AI nie modyfikuje klatki
    assert found and min(t for t, _ in found) >= 2.0             # nic przed pierwszym błyskiem
    roof = [c for _, c in found if c.box.y_max <= BEACON_LEFT[3] + 10]
    assert roof and all(BEACON_LEFT[0] - 20 <= c.box.center[0] <= BEACON_RIGHT[2] + 20 for c in roof)


@pytest.mark.skipif(not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(),
                    reason="brak modelu")
def test_end_to_end_with_part_a(tmp_path):
    from src.pipeline.run_video import process_video
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=6, fps=30, beacon_start_s=2, beacon_end_s=5)
    summary = process_video(video, CFG, output_dir=tmp_path / "out", overrides={"output.write_video": False})
    rows = [json.loads(line) for line in summary.jsonl_path.read_text().splitlines()]
    active = [r["timestamp_s"] for r in rows if r["emergency_active"]]
    # Pre-AI potrzebuje chwili na analizę migania (po przebudowie części A z 2026-12-01: ~0,87 s)
    assert len(rows) == 180 and 2.0 <= active[0] <= 3.0
    assert active[-1] < 5.0 + CFG["temporal"]["off_delay_s"] + 0.1
    assert summary.stats["beacon_source"].endswith("PreAIBeaconSource")


def test_flicker_score_unknown_until_fft_ready():
    young = track_to_candidate(light_track(spectral_purity=0.0, fft_hz=0.0), 0, 640, 360, 30.0, {})
    ready = track_to_candidate(light_track(spectral_purity=0.0, fft_hz=3.5), 0, 640, 360, 30.0, {})
    assert young.features.flicker_score is None and ready.features.flicker_score == 0.0
