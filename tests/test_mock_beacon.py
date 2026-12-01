"""Testy atrapy części A i fabryki BeaconSource."""
import numpy as np
import pytest

from scripts.make_synthetic_video import BEACON_LEFT, BLINKER, draw_frame
from src.config import load_config, merge_overrides
from src.interface.beacon_source import BeaconSource, create_beacon_source
from src.interface.mock_beacon import MockBeaconSource, hue_to_color


def run_frames(source, start_s, fps=30, count=20):
    all_cands = []
    for i in range(count):
        t = start_s + i / fps
        all_cands.extend(source.get_candidates(draw_frame(t, 2.0, 5.0), i, t))
    return all_cands


def test_factory_creates_mock():
    cfg = merge_overrides(load_config(), {"beacon.source": "src.interface.mock_beacon:MockBeaconSource"})
    assert isinstance(create_beacon_source(cfg), MockBeaconSource)   # domyślnie config wskazuje część A


def test_factory_rejects_bad_spec():
    cfg = merge_overrides(load_config(), {"beacon.source": "src.nie_istnieje:Klasa"})
    with pytest.raises(ImportError):
        create_beacon_source(cfg)


def test_mock_finds_beacon_on_roof():
    cands = run_frames(MockBeaconSource(load_config()), start_s=2.5)
    roof = [c for c in cands if c.box.y_max <= BEACON_LEFT[3] + 10 and c.box.y_min >= BEACON_LEFT[1] - 10]
    assert roof, "atrapa powinna znaleźć kogut"
    assert {c.features.color for c in roof} & {"red", "blue"}
    assert all(c.features.blob_area is not None and c.track_id is not None for c in cands)


def test_mock_silent_without_beacon_on_roof():
    cands = run_frames(MockBeaconSource(load_config()), start_s=0.0, count=55)
    assert all(c.box.y_min >= BLINKER[1] - 10 for c in cands)    # tylko kierunkowskaz


def test_hue_to_color():
    assert hue_to_color(0) == "red" and hue_to_color(110) == "blue" and hue_to_color(20) == "amber"


def test_abstract_cannot_instantiate():
    with pytest.raises(TypeError):
        BeaconSource({})


def test_mock_estimates_frequency():
    source = MockBeaconSource(load_config())
    freqs = [c.features.frequency_hz for c in run_frames(source, start_s=2.0, count=45)
             if c.box.y_min < 200 and c.features.frequency_hz]
    assert freqs and all(2.0 <= f <= 8.0 for f in freqs)       # kogut miga 4 Hz (każde światło)


def test_steady_light_is_not_a_candidate():
    frame = np.full((360, 640, 3), 60, np.uint8)
    frame[100:115, 300:330] = (0, 0, 255)                            # stale świecące czerwone światło
    source = MockBeaconSource(load_config())
    assert all(source.get_candidates(frame, i, i / 30) == [] for i in range(60))


def test_frequency_survives_camera_motion():
    source = MockBeaconSource(load_config())
    source.configure(30.0, None)
    freqs = []
    for i in range(60, 150):                                         # kamera przesuwa się 4 px / 3 klatki
        frame = np.roll(draw_frame(i / 30, 2.0, 5.0), 4 * (i - 60) // 3, axis=1)
        freqs += [c.features.frequency_hz for c in source.get_candidates(frame, i, i / 30) if c.box.y_max < 200]
    assert freqs and all(3.0 <= f <= 5.0 for f in freqs[-10:])       # każde światło miga 4 Hz
