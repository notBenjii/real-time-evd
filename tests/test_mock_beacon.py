"""Testy atrapy części A i fabryki BeaconSource."""
import pytest

from scripts.make_synthetic_video import BEACON_LEFT, BLINKER, draw_frame
from src.config import load_config, merge_overrides
from src.interface.beacon_source import BeaconSource, create_beacon_source
from src.interface.mock_beacon import MockBeaconSource, hue_to_color


def run_frames(source, start_s, fps=30, count=10):
    all_cands = []
    for i in range(count):
        t = start_s + i / fps
        all_cands.extend(source.get_candidates(draw_frame(t, 2.0, 5.0), i, t))
    return all_cands


def test_factory_creates_mock():
    assert isinstance(create_beacon_source(load_config()), MockBeaconSource)


def test_factory_rejects_bad_spec():
    cfg = merge_overrides(load_config(), {"beacon.source": "src.nie_istnieje:Klasa"})
    with pytest.raises(ImportError):
        create_beacon_source(cfg)


def test_mock_finds_beacon_on_roof():
    cands = run_frames(MockBeaconSource(load_config()), start_s=2.5)
    roof = [c for c in cands if c.box.y_max <= BEACON_LEFT[3] + 10 and c.box.y_min >= BEACON_LEFT[1] - 10]
    assert roof, "atrapa powinna znaleźć kogut"
    assert {c.features.color for c in roof} & {"red", "blue"}
    assert all(c.features.flicker_score is None for c in cands)  # brakujące cechy = None


def test_mock_silent_without_beacon_on_roof():
    cands = run_frames(MockBeaconSource(load_config()), start_s=0.0)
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
