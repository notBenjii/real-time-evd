"""Tryby live/replay bez prawdziwego okna (atrapa viewera)."""
import json
import threading
import time

import numpy as np
import pytest

from src.config import load_config, resolve_path
from src.pipeline import live_view
from src.pipeline.live_view import FrameSlot, Pacer, RunControl

CFG = load_config()
needs_model = pytest.mark.skipif(
    not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(), reason="brak modelu")


class FakeViewer:
    """Udaje okno: zapamiętuje pokazane klatki, po `quit_after` klatkach „naciska” q."""

    def __init__(self, quit_after=None, pause_at=None, pause_polls=20):
        self.shown, self.closed = [], False
        self.quit_after, self.pause_at, self.pause_polls = quit_after, pause_at, pause_polls
        self.paused_polls = None                         # None = jeszcze nie pauzowano

    def show(self, frame):
        self.shown.append(frame)

    def poll_key(self):
        time.sleep(0.002)
        if self.pause_at and len(self.shown) >= self.pause_at and self.paused_polls is None:
            self.paused_polls = 0
            return " "                                   # pauza...
        if self.paused_polls is not None and self.paused_polls < self.pause_polls:
            self.paused_polls += 1
            return " " if self.paused_polls == self.pause_polls else None   # ...i wznowienie
        if self.quit_after and len(self.shown) >= self.quit_after:
            return "q"
        return None

    def close(self):
        self.closed = True


def test_frame_slot_keeps_only_newest():
    slot = FrameSlot()
    assert slot.take_new() is None
    slot.put(np.zeros(1))
    slot.put(np.ones(1))
    assert slot.take_new()[0] == 1 and slot.take_new() is None      # stare klatki pominięte


def test_pacer_realtime_and_max():
    start = time.perf_counter()
    pacer = Pacer("realtime")
    for t in (0.0, 0.1, 0.2):
        pacer.wait(t)
    assert time.perf_counter() - start >= 0.19
    start = time.perf_counter()
    for t in (0.0, 5.0):
        Pacer("max").wait(t)
    assert time.perf_counter() - start < 0.05


def test_control_pause_and_stop():
    control = RunControl()
    control.toggle_pause()
    threading.Timer(0.05, control.toggle_pause).start()
    assert control.wait_if_paused() and control.paused_s >= 0.04
    control.stop()
    assert not control.wait_if_paused()


@needs_model
def test_live_mode_stops_on_q_and_still_writes_outputs(tmp_path, monkeypatch):
    from scripts.make_synthetic_video import make_synthetic_video
    from src.pipeline.run_video import run_live

    viewer = FakeViewer(quit_after=20, pause_at=5)
    monkeypatch.setattr(live_view, "make_viewer", lambda title: viewer)
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=6)
    summary = run_live(video, CFG, {}, tmp_path / "out", None, "max")
    stats = json.loads(summary.stats_path.read_text())
    assert stats["mode"] == "live" and 20 <= stats["frames"] < 180           # zatrzymane klawiszem q
    assert summary.video_path.stat().st_size > 0 and viewer.closed
    assert viewer.shown[0].shape == (360, 640, 3) and viewer.paused_polls == viewer.pause_polls


@needs_model
def test_live_realtime_pace(tmp_path, monkeypatch):
    from scripts.make_synthetic_video import make_synthetic_video
    from src.pipeline.run_video import run_live

    monkeypatch.setattr(live_view, "make_viewer", lambda title: FakeViewer())
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=1)
    start = time.perf_counter()
    run_live(video, CFG, {"output.write_video": False}, tmp_path / "out", None, "realtime")
    assert time.perf_counter() - start >= 0.9                                 # 1 s filmu ≈ 1 s
