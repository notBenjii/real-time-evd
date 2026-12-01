"""Weryfikacja kandydatów detektorem z cache per track.

YOLO na wycinku wokół koguta uruchamiamy najwyżej raz na `verify_interval_s`
dla danego tracka – w międzyczasie używamy zapamiętanego wyniku.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.config import seconds_to_frames
from src.inference.vehicle_detector import VehicleDetector
from src.types import BeaconCandidate, VehicleDetection


class RoiVerifier:
    """Callable dla kaskady: verify(kandydaci) -> {track_id: detekcje}."""

    def __init__(self, detector: VehicleDetector, detector_cfg: dict[str, Any], fps: float) -> None:
        """`detector_cfg` = sekcja detector (verify_interval_s)."""
        self.detector = detector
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

    def __call__(self, candidates: list[BeaconCandidate]) -> dict[int, list[VehicleDetection]]:
        stale = [c for c in candidates if not self._is_fresh(c.track_id)]
        if stale:
            start = time.perf_counter()
            results = self.detector.detect_rois(self.frame, [c.box for c in stale])
            self.inference_s += time.perf_counter() - start
            self.inference_runs += len(stale)
            for cand, dets in zip(stale, results):
                self.cache[cand.track_id] = (self.frame_id, dets)
        result = {c.track_id: self.cache[c.track_id][1] for c in candidates}
        self.last_detections = [d for dets in result.values() for d in dets]
        return result

    def _is_fresh(self, track_id: int | None) -> bool:
        entry = self.cache.get(track_id)
        return entry is not None and self.frame_id - entry[0] < self.interval

    def forget(self, track_ids: list[int]) -> None:
        """Czyści cache wygasłych tracków."""
        for tid in track_ids:
            self.cache.pop(tid, None)
