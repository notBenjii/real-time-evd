"""Tryb powtarzalny (--deterministic): wynik nie zależy od tego, jak szybko liczy się pełna klatka.

Źródło niepowtarzalności: w trybie asynchronicznym FullFrameScout odbiera wynik pełnej klatki „gdy
gotowy”, więc to, OD KTÓREJ klatki pipeline zna pojazdy, zależy od obciążenia komputera. Na filmie
syntetycznym tego nie widać (brak aut – wynik pełnej klatki na nic nie wpływa), dlatego test jest
na poziomie FullFrameScout, gdzie mechanizm działa.
"""
import numpy as np

from src.config import load_config, merge_overrides
from src.fusion.full_frame import FullFrameScout
from src.fusion.match import ClassRoles
from src.pipeline.run_video import build_parser, deterministic_overrides
from src.types import Box, VehicleDetection

FRAME = np.zeros((360, 640, 3), np.uint8)
CAR = VehicleDetection(Box(250, 100, 370, 200), "car", 0.9)


class Detector:
    """Pełna klatka gotowa po `ready_after` sprawdzeniach (udaje wolny / szybki komputer)."""

    def __init__(self, ready_after):
        self.ready_after, self.checks = ready_after, 0

    def submit_full(self, frame):
        self.checks = 0
        return [CAR]

    def full_ready(self, job):
        self.checks += 1
        return self.checks > self.ready_after

    def collect_full(self, job):
        return job


def fresh_frames(ready_after, deterministic):
    cfg = merge_overrides(load_config(), {"full_frame.interval_s": 0.25,
                                          **deterministic_overrides(deterministic)})
    scout = FullFrameScout(Detector(ready_after), cfg, ClassRoles(cfg["classes"]), fps=20)
    return [f for f in range(30) if scout.update(FRAME, f)]


def test_flag_turns_off_async_full_frame():
    assert build_parser().parse_args(["v.mp4", "--deterministic"]).deterministic
    assert deterministic_overrides(True) == {"full_frame.async_inference": False, "deterministic": True}
    assert deterministic_overrides(False) == {}


def test_async_depends_on_speed_deterministic_does_not():
    assert fresh_frames(0, False) != fresh_frames(3, False)          # asynchronicznie: zależy od tempa
    assert fresh_frames(0, True) == fresh_frames(3, True) == [0, 5, 10, 15, 20, 25]
