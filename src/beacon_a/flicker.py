"""Część A w pipeline zespołu: Pre-AI jako `BeaconSource`.

Podpięcie w config.yaml:
    beacon:
      source: "src.beacon_a.flicker:FlickerBeaconSource"

Dla każdej klatki roboczej woła `PreAIPipeline.process_bgr()` i zamienia tory świateł
na `BeaconCandidate` (ramka w pikselach TEJ klatki, score = track_prob, cechy migotania).
Szybki test: python -m src.beacon_a.flicker videos/film.mp4
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import numpy as np

from src.interface.beacon_source import BeaconSource
from src.pipeline.static_mask import StaticMask
from src.types import BeaconCandidate, BeaconFeatures, Box

from .blobs import HSV_MAX
from .contracts import LightTrack
from .pre_ai_config import PreAIConfig, active_profile, log_loaded_config
from .pre_ai_pipeline import PreAIPipeline

log = logging.getLogger(__name__)


class FlickerBeaconSource(BeaconSource):
    """Kandydaci = tory Pre-AI z track_prob ≥ beacon_a.min_candidate_prob (bez odbić i maski)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.params = config["beacon_a"]
        self.pre_ai = PreAIConfig.from_config(config)          # z profilem z beacon_a.profile
        self.profile = active_profile(config) or "domyślny"
        self.pipeline: PreAIPipeline | None = None

    def configure(self, fps: float, static_mask: StaticMask | None) -> None:
        super().configure(fps, static_mask)
        self.pipeline = None                              # rozmiar klatki poznamy przy pierwszej
        log_loaded_config(self.pre_ai, f"config.yaml (beacon_a, profil: {self.profile})", fps)

    def reset(self) -> None:
        """Czyści historię torów przed nowym filmem."""
        self.pipeline = None

    def get_candidates(self, frame: np.ndarray, frame_id: int, timestamp_s: float) -> list[BeaconCandidate]:
        """Migające światła w klatce BGR (klatka nie jest modyfikowana)."""
        pipeline = self._pipeline_for(frame)
        if pipeline.process_bgr(frame, frame_id) is None:
            return []                                     # bramka: brak błysków w tej klatce
        h, w = frame.shape[:2]
        tracks = pipeline.tracker.snapshot_tracks(self.params["min_candidate_prob"])
        cands = [self._to_candidate(t, frame_id, w, h) for t in tracks if not t.is_reflection]
        cands = [c for c in cands if not self._masked(c.box)]
        return cands[: self.params["max_candidates"]]

    def _pipeline_for(self, frame: np.ndarray) -> PreAIPipeline:
        """Tworzy kaskadę przy pierwszej klatce albo po zmianie rozmiaru klatki."""
        h, w = frame.shape[:2]
        p = self.pipeline
        if p is None or (p.native_w, p.native_h) != (w, h):
            self.pipeline = PreAIPipeline(w, h, self.fps or self.pre_ai.base_fps, self.pre_ai)
        return self.pipeline

    def _masked(self, box: Box) -> bool:
        """Środek ramki w masce statycznej (OSD, maska auta) – pomijamy."""
        return self.static_mask is not None and self.static_mask.contains(box)

    def _to_candidate(self, t: LightTrack, frame_id: int, w: int, h: int) -> BeaconCandidate:
        x0, y0, x1, y1 = t.bbox_norm
        box = Box(max(0.0, x0 * w), max(0.0, y0 * h), min(float(w), x1 * w), min(float(h), y1 * h))
        return BeaconCandidate(frame_id, box, float(t.track_prob), t.track_id, self._features(t, box))

    def _features(self, t: LightTrack, box: Box) -> BeaconFeatures:
        """Cechy w formacie zespołu; flicker_score = regularność (czystość widmowa)."""
        fps = self.fps or self.pre_ai.base_fps
        return BeaconFeatures(
            flicker_score=1.0 if t.is_multi_flash else t.spectral_purity,
            frequency_hz=t.hz or None, color=t.color, brightness=t.halo_value / HSV_MAX,
            blob_area=box.area, duration_s=t.age_frames / fps,
            extra={"crest_factor": t.crest_factor, "spectral_snr": t.spectral_snr, "fft_hz": t.fft_hz,
                   "halo_saturation": t.halo_saturation, "halo_isolation": t.halo_isolation,
                   "duty_cycle": t.duty_cycle, "motion_coherence": t.motion_coherence,
                   "is_paired_lightbar": t.is_paired_lightbar, "lightbar_group_id": t.lightbar_group_id,
                   "wigwag_corr": t.wigwag_corr, "is_multi_flash": t.is_multi_flash})


def _demo(path: str) -> None:
    """Wypisuje najlepszego kandydata co klatkę (podgląd działania adaptera)."""
    from src.config import load_config
    from src.pipeline.video_io import VideoReader

    cfg = load_config()
    reader = VideoReader(path, cfg["video"])
    source = FlickerBeaconSource(cfg)
    source.configure(reader.info.fps, None)
    for frame_id, timestamp_s, frame in reader:
        for c in source.get_candidates(frame, frame_id, timestamp_s)[:1]:
            log.info("klatka %d: tor %s %s score=%.2f %s %.1f Hz", frame_id, c.track_id, c.box.to_list(),
                     c.score, c.features.color, c.features.frequency_hz or 0.0)
    reader.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.beacon_a.flicker <film.mp4>")
    _demo(sys.argv[1])
