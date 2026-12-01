"""Weryfikacja kandydatów detektorem z cache per track.

YOLO na wycinku wokół koguta uruchamiamy najwyżej raz na `verify_interval_s`
dla danego tracka – w międzyczasie używamy zapamiętanego wyniku. Wynik BEZ koguta
(żadnej klasy z `verify_negative_classes`) sprawdzamy ponownie częściej – co `verify_negative_interval_s`:
model kogutów potrafi nie trafić na jednym wycinku (np. kogut w fazie zgaszonej), a bez tego taki
werdykt „brak koguta” blokował alarm przez całe verify_interval_s.
Gdy kogut leży na dachu pojazdu znanego z detekcji pełnoklatkowej (FullFrameScout),
wycinka w ogóle nie liczymy – bierzemy detekcje z pełnej klatki.

Modele tylko-wycinkowe (lightbar_model) liczą wtedy dalej, ale tylko one ("full_frame+roi").

`sources[track_id]` mówi, skąd był wynik w bieżącej klatce: "roi" / "full_frame" /
"full_frame+roi" / "cache" (do debug JSONL).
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
        self.negative_interval = seconds_to_frames(
            detector_cfg.get("verify_negative_interval_s", detector_cfg["verify_interval_s"]), fps)
        self.negative_classes = set(detector_cfg.get("verify_negative_classes") or [])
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
        known = {c.track_id: dets for c in stale if (dets := self._known(c)) is not None}
        self._run_rois([c for c in stale if c.track_id not in known], {}, None, "roi")
        self._run_rois([c for c in stale if c.track_id in known], known,
                       self.scout.roi_only_models if self.scout else set(), "full_frame+roi")
        result = {c.track_id: self.cache[c.track_id][1] for c in candidates}
        self.last_detections = [d for dets in result.values() for d in dets]
        return result

    def _known(self, cand: BeaconCandidate) -> list[VehicleDetection] | None:
        """Detekcje z pełnej klatki, gdy kogut leży na dachu znanego pojazdu (inaczej None)."""
        return self.scout.known_detections(cand.box, self.frame_id) if self.scout else None

    def _run_rois(self, cands: list[BeaconCandidate], known: dict[int, list[VehicleDetection]],
                  only: set[str] | None, source: str) -> None:
        """Wycinki dla `cands` (`only` = tylko te modele; pusty zbiór = bez sieci) + wynik do cache."""
        if not cands:
            return
        results: list[list[VehicleDetection]] = [[] for _ in cands]
        if only is None or only:
            start = time.perf_counter()
            results = self.detector.detect_rois(self.frame, [c.box for c in cands], only=only)
            self.inference_s += time.perf_counter() - start
            self.inference_runs += len(cands)
        for cand, dets in zip(cands, results):
            self.cache[cand.track_id] = (self.frame_id, known.get(cand.track_id, []) + dets)
            self.sources[cand.track_id] = source if (only is None or only) else "full_frame"

    def _is_fresh(self, track_id: int | None) -> bool:
        entry = self.cache.get(track_id)
        if entry is None:
            return False
        negative = self.negative_classes and not any(d.class_name in self.negative_classes for d in entry[1])
        return self.frame_id - entry[0] < (self.negative_interval if negative else self.interval)

    def forget(self, track_ids: list[int]) -> None:
        """Czyści cache wygasłych tracków."""
        for tid in track_ids:
            self.cache.pop(tid, None)
