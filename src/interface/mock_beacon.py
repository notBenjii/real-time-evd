"""Atrapa części A: prosta heurystyka „jasne + nasycone + zmienia się między klatkami”.

Służy tylko do testowania całego pipeline'u bez kodu kolegów.
Wypełnia cechy color, brightness, blob_area oraz zgrubnie frequency_hz i duration_s
(z odstępów między kolejnymi „zapaleniami” w tym samym miejscu). flicker_score zostaje None.

Uruchom: python -m src.interface.mock_beacon videos/film.mp4
"""
from __future__ import annotations

import logging
import statistics
import sys
from collections import deque
from typing import Any

import cv2
import numpy as np

from src.config import px, px_area
from src.interface.beacon_source import BeaconSource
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


class MockBeaconSource(BeaconSource):
    """Szuka jasnych, nasyconych plam, których jasność zmieniła się od poprzedniej klatki."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.params = config["beacon_mock"]
        self.reference_height = config["video"]["reference_height"]
        self.kernel: np.ndarray | None = None
        self.min_area = 0.0
        self.prev_value: np.ndarray | None = None
        self.onsets: deque[tuple[Box, float]] = deque()   # (gdzie, kiedy) – historia zapaleń

    def reset(self) -> None:
        self.prev_value = None
        self.kernel = None
        self.onsets.clear()

    def _scale_to(self, frame_h: int) -> None:
        """Progi z configu są dla 1080p – przeliczamy je raz na wysokość klatki."""
        size = max(1, round(px(self.params["morph_kernel_px"], frame_h, self.reference_height)))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        self.min_area = px_area(self.params["min_blob_area_px"], frame_h, self.reference_height)

    def get_candidates(self, frame: np.ndarray, frame_id: int,
                       timestamp_s: float) -> list[BeaconCandidate]:
        if self.kernel is None:
            self._scale_to(frame.shape[0])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]
        diff = self._frame_diff(value)
        mask = self._light_mask(hsv, diff)
        candidates = self._blobs_to_candidates(mask, hsv, diff, frame_id)[: self.params["max_candidates"]]
        self._add_timing_features(candidates, timestamp_s)
        return candidates

    def _add_timing_features(self, candidates: list[BeaconCandidate], now: float) -> None:
        """Częstotliwość = 1 / mediana odstępów między zapaleniami w tym samym miejscu."""
        p = self.params
        while self.onsets and now - self.onsets[0][1] > p["history_s"]:
            self.onsets.popleft()
        for cand in candidates:
            times = [t for box, t in self.onsets if self._same_place(box, cand.box)]
            if not times or now - times[-1] >= p["min_onset_gap_s"]:
                times.append(now)
                self.onsets.append((cand.box, now))
            intervals = [b - a for a, b in zip(times, times[1:])]
            cand.features.duration_s = now - times[0]
            cand.features.frequency_hz = 1.0 / statistics.median(intervals) if intervals else None

    @staticmethod
    def _same_place(a: Box, b: Box) -> bool:
        (ax, ay), (bx, by) = a.center, b.center
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= max(a.diagonal, b.diagonal)

    def _frame_diff(self, value: np.ndarray) -> np.ndarray:
        """Bezwzględna zmiana jasności względem poprzedniej klatki (pierwsza klatka = zera)."""
        diff = np.zeros_like(value) if self.prev_value is None else cv2.absdiff(value, self.prev_value)
        self.prev_value = value
        return diff

    def _light_mask(self, hsv: np.ndarray, diff: np.ndarray) -> np.ndarray:
        """Maska pikseli: jasne I nasycone I migające."""
        p = self.params
        bright = cv2.inRange(hsv, (0, p["min_saturation"], p["min_value"]), (179, 255, 255))
        changing = (diff >= p["min_frame_diff"]).astype(np.uint8) * 255
        # Rozszerzamy maskę zmian, bo zmienia się głównie brzeg plamy, a chcemy całą plamę.
        changing = cv2.dilate(changing, self.kernel)
        mask = cv2.bitwise_and(bright, changing)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

    def _blobs_to_candidates(self, mask: np.ndarray, hsv: np.ndarray, diff: np.ndarray,
                             frame_id: int) -> list[BeaconCandidate]:
        """Spójne składowe maski -> kandydaci, posortowani malejąco po score."""
        p = self.params
        max_area = p["max_blob_area_frac"] * mask.shape[0] * mask.shape[1]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        result = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if self.min_area <= area <= max_area:
                result.append(self._make_candidate(labels[y:y + h, x:x + w] == i, hsv[y:y + h, x:x + w],
                                                   diff[y:y + h, x:x + w], Box.from_xywh(x, y, w, h),
                                                   frame_id, float(area)))
        return sorted(result, key=lambda c: c.score, reverse=True)

    def _make_candidate(self, blob: np.ndarray, hsv_crop: np.ndarray, diff_crop: np.ndarray,
                        box: Box, frame_id: int, area: float) -> BeaconCandidate:
        """Liczy cechy jednej plamy."""
        hue = float(np.median(hsv_crop[:, :, 0][blob]))
        brightness = float(hsv_crop[:, :, 2][blob].mean()) / 255.0
        score = min(1.0, float(diff_crop[blob].mean()) / self.params["score_diff_scale"])
        features = BeaconFeatures(color=hue_to_color(hue), brightness=brightness, blob_area=area)
        return BeaconCandidate(frame_id=frame_id, box=box, score=score, features=features)


if __name__ == "__main__":
    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.interface.mock_beacon <film.mp4>")
    from src.pipeline.video_io import VideoReader

    source = MockBeaconSource(load_config())
    for frame_id, timestamp_s, frame in VideoReader(sys.argv[1]):
        cands = source.get_candidates(frame, frame_id, timestamp_s)
        if cands:
            log.info("klatka %d: %d kandydatów, najlepszy %s score=%.2f %s %s Hz", frame_id, len(cands),
                     cands[0].box.to_list(), cands[0].score, cands[0].features.color,
                     cands[0].features.frequency_hz)
