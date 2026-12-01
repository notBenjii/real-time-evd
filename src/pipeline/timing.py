"""Pomiar czasu: FPS całego pipeline'u (średnia krocząca) i czas każdego etapu."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator


class FpsMeter:
    """FPS z ostatnich `window_s` sekund czasu rzeczywistego."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.window_s = window_s
        self.stamps: deque[float] = deque()
        self.first: float | None = None
        self.ticks = 0

    def tick(self) -> float:
        """Zaznacza koniec klatki i zwraca bieżący FPS."""
        now = time.perf_counter()
        self.first = self.first or now
        self.ticks += 1
        self.stamps.append(now)
        while len(self.stamps) > 2 and now - self.stamps[0] > self.window_s:
            self.stamps.popleft()
        if len(self.stamps) < 2:
            return 0.0
        return (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0])

    def average(self) -> float:
        """Średni FPS od pierwszego do ostatniego tick()."""
        if self.ticks < 2 or not self.stamps:
            return 0.0
        return (self.ticks - 1) / max(self.stamps[-1] - self.first, 1e-9)


class StageTimer:
    """Sumuje czas etapów: `with timer.stage("beacon"): ...`."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.totals[name] += time.perf_counter() - start

    def add(self, name: str, seconds: float) -> None:
        self.totals[name] += seconds

    def summary_ms(self, frames: int) -> dict[str, float]:
        """Średni czas etapu na klatkę w milisekundach."""
        return {name: round(1000 * total / max(frames, 1), 3) for name, total in self.totals.items()}
