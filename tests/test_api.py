"""Test integracyjny: pętla po klatkach DOKŁADNIE tak, jak wywoła nas część A.

Część A dekoduje wideo przez PyAV, sama znajduje kandydatów i woła
EmergencyVerifier.process() na każdej klatce (także z pustą listą).
"""
import json

import numpy as np
import pytest

from scripts.make_synthetic_video import BEACON_LEFT, BEACON_RIGHT, make_synthetic_video
from src.api import EmergencyVerifier, OutputWriter
from src.config import load_config, resolve_path
from src.pipeline.video_io import VideoReader
from src.types import BeaconCandidate, BeaconFeatures, Box

CFG = load_config()
pytestmark = pytest.mark.skipif(not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(),
                                reason="brak modelu – uruchom python -m src.train.export")
BEACON_ON, BEACON_OFF = 2.0, 5.0


def fake_part_a(frame_id: int, t: float) -> list[BeaconCandidate]:
    """Udaje część A: w czasie migania zwraca naprzemiennie lewą/prawą lampę z cechami."""
    if not BEACON_ON <= t < BEACON_OFF:
        return []
    lamp = BEACON_LEFT if int(t * 8) % 2 else BEACON_RIGHT
    features = {"color": "blue", "frequency_hz": 4.0, "crest_factor": 4.2}   # crest_factor -> extra
    return [BeaconCandidate(frame_id, Box(*lamp), 0.9, track_id=7, features=features)]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    video = make_synthetic_video(tmp / "s.mp4", 6, 30, BEACON_ON, BEACON_OFF)
    reader = VideoReader(video, CFG["video"])
    verifier = EmergencyVerifier(CFG, fps=reader.info.fps, scale=reader.info.scale)
    writer = OutputWriter(CFG, video, fps=reader.info.fps, output_dir=tmp / "out")
    results, untouched = [], True
    for frame_id, t, frame in reader:                       # <- pętla części A
        checksum = frame.sum()
        result = verifier.process(frame, frame_id, t, fake_part_a(frame_id, t))
        writer.write(frame, result)
        untouched &= frame.sum() == checksum                # klatki nie wolno modyfikować
        results.append(result)
    reader.close()
    return results, writer.close(verifier.stats()), untouched


def test_frame_is_not_modified(run):
    assert run[2]


def test_alarm_on_fast_and_off_after_beacon_stops(run):
    results = run[0]
    active = [r.timestamp_s for r in results if r.emergency_active]
    assert BEACON_ON <= active[0] <= BEACON_ON + 0.2          # on_delay_s = 0.1
    assert active[-1] < BEACON_OFF + CFG["temporal"]["off_delay_s"] + 0.1
    assert not results[-1].emergency_active                   # wygasł przy pustych listach


def test_lightbar_covers_both_lamps(run):
    v = next(r for r in run[0] if r.timestamp_s >= 3.0).vehicles[0]
    assert v.lightbar_box.x_min <= BEACON_LEFT[0] and v.lightbar_box.x_max >= BEACON_RIGHT[2]


def test_outputs_written_and_schema(run):
    summary = run[1]
    lines = summary.jsonl_path.read_text().splitlines()
    assert len(lines) == 180 and summary.video_path.stat().st_size > 0
    row = json.loads(lines[90])
    assert set(row) == {"frame_id", "timestamp_s", "emergency_active", "vehicles"}
    assert set(row["vehicles"][0]) == {"confidence", "box_2d", "lightbar_box_2d"}
    assert summary.stats["funnel"]["0_klatki_bez_kandydatow"] == 180 - summary.stats["funnel"]["1_kandydaci"]


def test_empty_candidates_skip_detector():
    verifier = EmergencyVerifier(CFG, fps=30)
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(10):
        assert not verifier.process(frame, i, i / 30, []).emergency_active
    assert verifier.verifier.inference_runs == 0


def test_candidates_in_static_mask_are_dropped():
    verifier = EmergencyVerifier(CFG, fps=30)
    frame = np.zeros((360, 640, 3), np.uint8)
    on_hood = BeaconCandidate(0, Box(300, 345, 320, 352), 0.95, track_id=1, features={"color": "blue"})
    for i in range(10):
        assert not verifier.process(frame, i, i / 30, [on_hood]).emergency_active   # dolny pas = maska auta
    assert verifier.stats()["funnel"]["0b_kandydaci_w_masce"] == 10
    assert verifier.static_mask.array[350, 310] == 255                               # maska dostępna dla części A
