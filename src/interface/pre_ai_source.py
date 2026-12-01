"""Adapter części A (moduł Pre-AI z src/beacon_a) do naszego interfejsu BeaconSource.

Pre-AI ma własną pętlę (PreAISession), ale jego rdzeń – PreAIPipeline.process() – przetwarza
JEDNĄ klatkę. Wołamy go z naszej pętli dla KAŻDEJ klatki, więc:
- jedno dekodowanie (nasz VideoReader), klatka przez referencję, bez kopii i bez modyfikacji,
- każda klatka dostaje decyzję (JSONL z regulaminu), a nie tylko te powyżej progu Pre-AI.

Tory świateł Pre-AI (LightTrack) -> BeaconCandidate:
  box = bbox_norm x rozmiar klatki, score = track_prob, track_id = id toru Pre-AI,
  cechy: color, frequency_hz (hz), flicker_score (spectral_purity), brightness (halo_value/255),
  blob_area, duration_s; wszystkie pozostałe pola toru + frame_probability -> features.extra.

Kodu w src/beacon_a/ NIE zmieniamy. Ustawienia: config.yaml -> beacon_a.
"""
from __future__ import annotations

import logging
from dataclasses import fields
from typing import Any

import cv2
import numpy as np

from src.beacon_a.contracts import LightTrack
from src.beacon_a.pre_ai_pipeline import PipelineStats, PreAIConfig, PreAIPipeline
from src.interface.beacon_source import BeaconSource
from src.types import BeaconCandidate, BeaconFeatures, Box

log = logging.getLogger(__name__)
STANDARD_FROM_TRACK = {"track_id", "color", "cx_norm", "cy_norm", "w_norm", "h_norm", "hz", "spectral_purity",
                       "halo_value", "track_prob", "age_frames"}


class _ArrayFrame:
    """Udaje av.VideoFrame dla PreAIPipeline (używa tylko: reformat, to_ndarray, time)."""

    __slots__ = ("array", "time")

    def __init__(self, array: np.ndarray, time: float) -> None:
        self.array, self.time = array, time

    def to_ndarray(self, format: str = "bgr24") -> np.ndarray:  # noqa: A002 – nazwa jak w PyAV
        return self.array                                         # bez kopii; Pre-AI tylko czyta

    def reformat(self, width: int, height: int, format: str = "bgr24",  # noqa: A002
                 interpolation: str | None = None) -> _ArrayFrame:
        return _ArrayFrame(cv2.resize(self.array, (width, height), interpolation=cv2.INTER_AREA), self.time)


def pre_ai_config(params: dict[str, Any]) -> PreAIConfig:
    """PreAIConfig z nadpisaniami z config.yaml; próg pakietu obniżony do min_frame_prob."""
    known = {f.name for f in fields(PreAIConfig)}
    overrides = params.get("pre_ai") or {}
    unknown = set(overrides) - known
    if unknown:
        raise KeyError(f"beacon_a.pre_ai: nieznane pola PreAIConfig {sorted(unknown)}")
    tuples = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
              for k, v in overrides.items()}
    return PreAIConfig(**{**tuples, "prob_threshold": params["min_frame_prob"]})


def track_to_candidate(track: LightTrack, frame_id: int, w: int, h: int, fps: float,
                       extra: dict[str, Any]) -> BeaconCandidate:
    """Jeden tor światła Pre-AI -> nasz kandydat (ramka w pikselach klatki roboczej)."""
    box = Box.from_center(track.cx_norm * w, track.cy_norm * h, track.w_norm * w, track.h_norm * h).clip(w, h)
    features = BeaconFeatures(
        flicker_score=track.spectral_purity, frequency_hz=track.hz if track.hz > 0 else None,
        color=track.color, brightness=track.halo_value / 255.0, blob_area=box.area,
        duration_s=track.age_frames / fps if fps else None,
        extra={**{f.name: getattr(track, f.name) for f in fields(LightTrack)
                  if f.name not in STANDARD_FROM_TRACK}, **extra})
    return BeaconCandidate(frame_id, box, float(track.track_prob), track.track_id, features)


class PreAIBeaconSource(BeaconSource):
    """Część A (Pre-AI) jako BeaconSource – wpinana w config.yaml: beacon.source."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.params = config["beacon_a"]
        self.reset()

    def reset(self) -> None:
        self.pipeline: PreAIPipeline | None = None
        self.stats = PipelineStats()

    def _start(self, frame: np.ndarray) -> None:
        """Pre-AI potrzebuje rozmiaru klatki i FPS – tworzymy go przy pierwszej klatce."""
        h, w = frame.shape[:2]
        fps = self.fps or 30.0
        self.pipeline = PreAIPipeline(w, h, fps, pre_ai_config(self.params), self.stats)
        log.info("Pre-AI: klatka %dx%d -> robocza Pre-AI %dx%d, %.2f FPS, próg pakietu %.2f",
                 w, h, self.pipeline.proc_w, self.pipeline.proc_h, fps, self.params["min_frame_prob"])

    def get_candidates(self, frame: np.ndarray, frame_id: int, timestamp_s: float) -> list[BeaconCandidate]:
        if self.pipeline is None:
            self._start(frame)
        packet = self.pipeline.process(_ArrayFrame(frame, timestamp_s), frame_id)
        if packet is None:                            # brak błysku albo pewność klatki < min_frame_prob
            return []
        h, w = frame.shape[:2]
        extra = {"frame_probability": packet.frame_probability, "light_mode": packet.light_mode,
                 "active_event_id": packet.active_event_id}
        return [track_to_candidate(t, frame_id, w, h, self.pipeline.fps, extra) for t in packet.tracks
                if t.track_prob >= self.params["min_track_prob"]
                and not (self.params["skip_reflections"] and t.is_reflection)]
