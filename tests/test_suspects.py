"""Podejrzane momenty z części A (przyspieszenie oznaczania) i szybkie klawisze narzędzia."""
from types import SimpleNamespace

from scripts.label_intervals import LabelSession
from scripts.make_synthetic_video import make_synthetic_video
from src.config import load_config, merge_overrides
from src.eval.labels import Interval, VideoLabels
from src.eval.suspects import SuspectScanner, group_moments


def test_group_moments():
    assert group_moments([1.0, 1.1, 1.5, 4.0, 4.2, 9.0], gap_s=1.0) == [(1.0, 1.5), (4.0, 4.2), (9.0, 9.0)]
    assert group_moments([], 1.0) == []
    assert group_moments([1.0, 1.1, 1.5, 4.0, 9.0], gap_s=1.0, min_duration_s=0.3) == [(1.0, 1.5)]


def test_scanner_finds_beacon_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr("src.eval.suspects.CACHE_DIR", str(tmp_path / "cache"))
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=6, beacon_start_s=2.0, beacon_end_s=5.0)
    scanner = SuspectScanner(video, load_config(), min_prob=0.3, gap_s=1.0)
    scanner.run()
    assert scanner.done and scanner.progress == 1.0 and scanner.moments
    assert all(2.0 <= start <= 5.5 for start, _ in scanner.moments)          # tylko w czasie migania
    again = SuspectScanner(video, load_config(), min_prob=0.3, gap_s=1.0)
    assert again._load_cache() and again.moments == scanner.moments          # z pamięci podręcznej


def session_for(tmp_path, labels):
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=3)
    params = merge_overrides(load_config(), {})["evaluation"]
    session = LabelSession(video, labels, params, tmp_path / "s.json")
    session.read(0)
    return session


def test_quick_negative_keys(tmp_path):
    session = session_for(tmp_path, VideoLabels("s.mp4"))
    assert session.handle_key(ord("h")) is False and session.labels.category == "hard_negative_dashcam"
    with_interval = session_for(tmp_path, VideoLabels("s.mp4", "positive", [Interval(1.0, 2.0)]))
    assert with_interval.handle_key(ord("n")) is True and with_interval.labels.category == "positive"


def test_speed_and_suspect_jump(tmp_path):
    session = session_for(tmp_path, VideoLabels("s.mp4"))
    session.handle_key(ord("+")), session.handle_key(ord("+"))
    assert session.speed == 4
    session.advance()
    assert session.frame_id == 4
    session.scanner = SimpleNamespace(moments=[(1.5, 2.0), (2.5, 2.6)], done=True)
    session.handle_key(ord("m"))
    assert abs(session.t - 1.0) < 0.05                                      # 0,5 s przed momentem
    session.handle_key(ord("m"))
    assert abs(session.t - 2.0) < 0.05
