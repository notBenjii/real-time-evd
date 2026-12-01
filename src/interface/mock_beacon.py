"""Atrapa części A: śledzone jasne, nasycone plamy + liczenie ich zapaleń.

1. Jasne i nasycone piksele (poza maską statyczną: OSD, maska auta) -> plamy.
2. Plamy śledzone trackerem IoU (ruch kamery nie psuje pomiaru – liczymy miganie TORU,
   a nie stałych pikseli).
3. Zapalenie = plama pojawia się po przerwie (albo pierwszy raz). Stałe światła (reflektory,
   światła stopu) nie mają kolejnych zapaleń, więc nie są kandydatami.
   W focus_rois (dach pojazdu z detekcji pełnoklatkowej) progi jasności/nasycenia są niższe
   (focus_threshold_factor) – w dzień kogut ma mały kontrast.
4. Kandydat = tor z >= min_onsets zapaleniami w oknie history_s. Cechy: color, brightness,
   blob_area, frequency_hz, duration_s, flicker_score (= regularność odstępów).

Służy tylko do testowania pipeline'u bez kodu kolegów.
Uruchom: python -m src.interface.mock_beacon videos/film.mp4
"""
from __future__ import annotations

import logging
import statistics
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.config import px, px_area
from src.interface.beacon_source import BeaconSource
from src.tracking.tracker import IoUTracker
from src.types import BeaconCandidate, BeaconFeatures, Box

log = logging.getLogger(__name__)


def hue_to_color(hue: float) -> str:
    """Zamienia odcień HSV (OpenCV: 0–179) na nazwę koloru koguta."""
    if hue < 10 or hue >= 160:
        return "red"
    if hue < 30:
        return "amber"
    if 90 <= hue < 135:
        return "blue"
    return "other"


@dataclass
class Blob:
    """Jasna plama w jednej klatce (pola `box` i `track_id` – wymagane przez tracker)."""

    box: Box
    hue: float
    brightness: float
    area: float
    track_id: int | None = None


@dataclass
class BlobHistory:
    last_seen: int
    onsets: deque = field(default_factory=deque)     # czasy zapaleń [s]


class MockBeaconSource(BeaconSource):
    """Kandydaci = śledzone plamy, które migają (wielokrotnie się zapalają)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.params = config["beacon_mock"]
        self.reference_height = config["video"]["reference_height"]
        self.reset()

    def reset(self) -> None:
        self.kernel: np.ndarray | None = None
        self.min_area = 0.0
        self.tracker: IoUTracker | None = None
        self.history: dict[int, BlobHistory] = {}

    def _scale_to(self, frame_h: int) -> None:
        """Progi z configu są dla 1080p – przeliczamy je raz na wysokość klatki; start trackera."""
        p = self.params
        size = max(1, round(px(p["morph_kernel_px"], frame_h, self.reference_height)))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        self.min_area = px_area(p["min_blob_area_px"], frame_h, self.reference_height)
        self.tracker = IoUTracker({"iou_threshold": 0.1, "center_dist_frac": p["track_center_dist_frac"],
                                   "max_age_s": p["max_off_s"]}, self.fps or 30.0)

    def get_candidates(self, frame: np.ndarray, frame_id: int,
                       timestamp_s: float) -> list[BeaconCandidate]:
        if self.kernel is None:
            self._scale_to(frame.shape[0])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blobs = self._find_blobs(hsv)
        for expired in self.tracker.update(blobs, frame_id):
            self.history.pop(expired, None)
        candidates = [c for b in blobs if (c := self._to_candidate(b, frame_id, timestamp_s))]
        return sorted(candidates, key=lambda c: c.score, reverse=True)[: self.params["max_candidates"]]

    def _light_mask(self, hsv: np.ndarray) -> np.ndarray:
        """Piksele jasne I nasycone, poza maską statyczną; w focus_rois z niższymi progami."""
        p = self.params
        mask = cv2.inRange(hsv, (0, p["min_saturation"], p["min_value"]), (179, 255, 255))
        if self.focus_rois:
            mask = cv2.bitwise_or(mask, self._focus_mask(hsv))
        if self.static_mask is not None and self.static_mask.array is not None:
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(self.static_mask.array))   # OSD, maska auta
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

    def _focus_mask(self, hsv: np.ndarray) -> np.ndarray:
        """Światła z obniżonymi progami, tylko wewnątrz focus_rois."""
        p, f = self.params, self.params["focus_threshold_factor"]
        loose = cv2.inRange(hsv, (0, p["min_saturation"] * f, p["min_value"] * f), (179, 255, 255))
        region = np.zeros(loose.shape, np.uint8)
        for roi in self.focus_rois:
            x0, y0, x1, y1 = roi.to_int()
            region[y0:y1, x0:x1] = 255
        return cv2.bitwise_and(loose, region)

    def _find_blobs(self, hsv: np.ndarray) -> list[Blob]:
        """Spójne składowe maski świateł z filtrem rozmiaru."""
        mask = self._light_mask(hsv)
        max_area = self.params["max_blob_area_frac"] * mask.shape[0] * mask.shape[1]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if self.min_area <= area <= max_area:
                pixels = hsv[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i]
                blobs.append(Blob(Box.from_xywh(x, y, w, h), float(np.median(pixels[:, 0])),
                                  float(pixels[:, 2].mean()) / 255.0, float(area)))
        return blobs

    def _to_candidate(self, blob: Blob, frame_id: int, now: float) -> BeaconCandidate | None:
        """Aktualizuje historię toru; zwraca kandydata, gdy tor miga."""
        p = self.params
        hist = self.history.get(blob.track_id)
        if hist is None or frame_id - hist.last_seen > 1:       # nowa plama albo powrót po przerwie
            hist = self.history.setdefault(blob.track_id, BlobHistory(frame_id))
            hist.onsets.append(now)
        hist.last_seen = frame_id
        while now - hist.onsets[0] > p["history_s"]:
            hist.onsets.popleft()
        if len(hist.onsets) < p["min_onsets"]:
            return None
        return BeaconCandidate(frame_id, blob.box, min(1.0, len(hist.onsets) / p["score_onsets"]),
                               blob.track_id, self._features(blob, hist.onsets, now))

    @staticmethod
    def _features(blob: Blob, onsets: deque, now: float) -> BeaconFeatures:
        """Cechy plamy: kolor, jasność, pole + częstotliwość i regularność zapaleń."""
        intervals = [b - a for a, b in zip(onsets, list(onsets)[1:])]
        regularity = None
        if len(intervals) >= 3:
            regularity = max(0.0, 1.0 - statistics.pstdev(intervals) / statistics.mean(intervals))
        return BeaconFeatures(color=hue_to_color(blob.hue), brightness=blob.brightness, blob_area=blob.area,
                              frequency_hz=1.0 / statistics.median(intervals), duration_s=now - onsets[0],
                              flicker_score=regularity)


if __name__ == "__main__":
    from src.config import load_config
    from src.pipeline.video_io import VideoReader

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.interface.mock_beacon <film.mp4>")
    cfg = load_config()
    reader = VideoReader(sys.argv[1], cfg["video"])
    source = MockBeaconSource(cfg)
    source.configure(reader.info.fps, None)
    for frame_id, timestamp_s, frame in reader:
        for c in source.get_candidates(frame, frame_id, timestamp_s)[:1]:
            log.info("klatka %d: tor %s %s score=%.2f %s %.1f Hz", frame_id, c.track_id, c.box.to_list(),
                     c.score, c.features.color, c.features.frequency_hz)
    reader.close()
