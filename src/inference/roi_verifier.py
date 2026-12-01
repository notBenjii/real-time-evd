"""Weryfikacja kandydatów detektorem z cache per track.

YOLO na wycinku wokół koguta uruchamiamy najwyżej raz na `verify_interval_s`
dla danego tracka – w międzyczasie używamy zapamiętanego wyniku.
Gdy kogut leży na dachu pojazdu znanego z detekcji pełnoklatkowej (FullFrameScout),
wycinka w ogóle nie liczymy – bierzemy detekcje z pełnej klatki.

`sources[track_id]` mówi, skąd był wynik w bieżącej klatce: "roi" / "full_frame" / "cache"
(do debug JSONL).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.config import seconds_to_frames
from src.fusion.full_frame import FullFrameScout
from src.inference.vehicle_detector import VehicleDetector
from src.types import BeaconCandidate, VehicleDetection


class RoiVerifier:
    """Callable dla kaskady: verify(kandydaci) -> {track_id: detekcje}."""

    def __init__(self, detector: VehicleDetector, detector_cfg: dict[str, Any], fps: float,
                 scout: FullFrameScout | None = None) -> None:
        """`detector_cfg` = sekcja detector (verify_interval_s); `scout` = ścieżka „pojazd najpierw”."""
        self.detector, self.scout = detector, scout
        self.sources: dict[int, str] = {}
        self.interval = seconds_to_frames(detector_cfg["verify_interval_s"], fps)
        self.cache: dict[int, tuple[int, list[VehicleDetection]]] = {}
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.inference_runs = 0          # ile wycinków faktycznie poszło do sieci (statystyki)
        self.inference_s = 0.0           # łączny czas sieci (statystyki)
        self.last_detections: list[VehicleDetection] = []   # do rysowania

    def set_frame(self, frame: np.ndarray, frame_id: int) -> None:
        """Wołane przez pipeline przed kaskadą dla każdej klatki."""
        self.frame, self.frame_id = frame, frame_id
        self.last_detections = []
        self.sources = {}

    def __call__(self, candidates: list[BeaconCandidate]) -> dict[int, list[VehicleDetection]]:
        stale = [c for c in candidates if not self._is_fresh(c.track_id)]
        self.sources = {c.track_id: "cache" for c in candidates}
        to_roi = [c for c in stale if not self._from_full_frame(c)]
        if to_roi:
            start = time.perf_counter()
            results = self.detector.detect_rois(self.frame, [c.box for c in to_roi])
            self.inference_s += time.perf_counter() - start
            self.inference_runs += len(to_roi)
            for cand, dets in zip(to_roi, results):
                self.cache[cand.track_id] = (self.frame_id, dets)
                self.sources[cand.track_id] = "roi"
        result = {c.track_id: self.cache[c.track_id][1] for c in candidates}
        self.last_detections = [d for dets in result.values() for d in dets]
        return result

    def _from_full_frame(self, cand: BeaconCandidate) -> bool:
        """Kogut na dachu pojazdu znanego z pełnej klatki -> wynik bez detect_roi."""
        known = self.scout.known_detections(cand.box, self.frame_id) if self.scout else None
        if known is None:
            return False
        self.cache[cand.track_id] = (self.frame_id, known)
        self.sources[cand.track_id] = "full_frame"
        return True

    def _is_fresh(self, track_id: int | None) -> bool:
        entry = self.cache.get(track_id)
        return entry is not None and self.frame_id - entry[0] < self.interval

    def forget(self, track_ids: list[int]) -> None:
        """Czyści cache wygasłych tracków."""
        for tid in track_ids:
            self.cache.pop(tid, None)
