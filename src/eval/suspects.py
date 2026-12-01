"""Podejrzane momenty filmu wg części A – przyspieszenie ręcznego oznaczania.

W tle przepuszczamy cały film przez część A (Pre-AI, bez YOLO) i zapisujemy chwile, w których
pojawia się kandydat >= min_prob. Przy długim nagraniu BEZ koguta oznaczający ogląda tylko te
chwile, a nie cały film. Wynik w pamięci podręcznej: outputs/suspects/<film>.json.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from src.config import merge_overrides, resolve_path

log = logging.getLogger(__name__)
CACHE_DIR = "outputs/suspects"


def group_moments(times: list[float], gap_s: float, min_duration_s: float = 0.0) -> list[tuple[float, float]]:
    """Czasy klatek z kandydatem -> przedziały (start, koniec), łączone, gdy przerwa <= gap_s.

    Krótsze niż min_duration_s odrzucamy: kogut miga sekundami, pojedyncze błyski to zwykle szum.
    """
    moments: list[list[float]] = []
    for t in sorted(times):
        if moments and t - moments[-1][1] <= gap_s:
            moments[-1][1] = t
        else:
            moments.append([t, t])
    return [(round(a, 2), round(b, 2)) for a, b in moments if b - a >= min_duration_s]


class SuspectScanner(threading.Thread):
    """Skan filmu częścią A w osobnym wątku; `moments`, `progress` i `done` czytane przez UI."""

    def __init__(self, video: Path, config: dict[str, Any], min_prob: float, gap_s: float,
                 min_duration_s: float = 0.0) -> None:
        super().__init__(name="suspects", daemon=True)
        self.video, self.min_prob, self.gap_s, self.min_duration_s = video, min_prob, gap_s, min_duration_s
        self.config = merge_overrides(config, {"beacon_a.min_frame_prob": min_prob})
        self.cache = resolve_path(CACHE_DIR) / f"{video.stem}.json"
        self.moments: list[tuple[float, float]] = []
        self.progress, self.done, self.error = 0.0, False, None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            if not self._load_cache():
                self._scan()
        except Exception as exc:  # noqa: BLE001 – skan jest pomocą, nie może wywrócić oznaczania
            self.error = str(exc)
            log.warning("Skan części A nie powiódł się: %s", exc)
        self.done = True

    def _cache_key(self) -> dict[str, Any]:
        stat = self.video.stat()
        return {"size": stat.st_size, "mtime": stat.st_mtime, "min_prob": self.min_prob, "gap_s": self.gap_s,
                "min_duration_s": self.min_duration_s}

    def _load_cache(self) -> bool:
        if not self.cache.exists():
            return False
        data = json.loads(self.cache.read_text())
        if data.get("key") != self._cache_key():
            return False
        self.moments, self.progress = [tuple(m) for m in data["moments"]], 1.0
        return True

    def _scan(self) -> None:
        from src.interface.pre_ai_source import PreAIBeaconSource   # import tu: ciężkie zależności
        from src.pipeline.video_io import VideoReader

        reader = VideoReader(self.video, self.config["video"])
        source = PreAIBeaconSource(self.config)
        source.configure(reader.info.fps, None)
        total, times = max(reader.info.frame_count, 1), []
        for frame_id, t, frame in reader:
            if self._stop.is_set():
                reader.close()
                return
            if any(c.score >= self.min_prob for c in source.get_candidates(frame, frame_id, t)):
                times.append(t)
                self.moments = group_moments(times, self.gap_s, self.min_duration_s)
            self.progress = min(1.0, (frame_id + 1) / total)
        reader.close()
        self.moments = group_moments(times, self.gap_s, self.min_duration_s)
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(json.dumps({"key": self._cache_key(), "moments": self.moments}))
