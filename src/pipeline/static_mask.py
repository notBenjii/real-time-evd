"""Maska obszarów, których NIE analizujemy (nagrania z kamer samochodowych).

- dolny pas kadru (maska auta, deska rozdzielcza) – ułamek wysokości z configu,
- prostokąty z configu (ułamki szerokości/wysokości),
- OSD (data, godzina, prędkość) wykrywane automatycznie w pierwszych sekundach filmu:
  piksele z ostrymi krawędziami, które NIE zmieniają się, choć reszta obrazu się rusza.

Jedno dekodowanie: maska uczy się „w locie” z klatek, które i tak przechodzą przez pipeline
(przez pierwsze `analysis_s` działa tylko pas dolny + prostokąty).
Wartość 255 = obszar pomijany. Rozdzielczość = klatka robocza.
"""
from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from src.config import seconds_to_frames
from src.types import Box

log = logging.getLogger(__name__)


class StaticMask:
    """Maska statyczna jednego filmu. `array` (uint8) jest gotowa od pierwszej klatki."""

    def __init__(self, cfg: dict[str, Any], fps: float) -> None:
        self.cfg, self.osd_cfg = cfg, cfg["auto_osd"]
        self.array: np.ndarray | None = None
        self.osd_boxes: list[Box] = []
        self.max_frames = seconds_to_frames(self.osd_cfg["max_analysis_s"], fps)
        self.sample_every = max(1, seconds_to_frames(self.osd_cfg["sample_every_s"], fps))
        self.finished = not (cfg["enabled"] and self.osd_cfg["enabled"])
        self._last_frame_id = -1
        self._edges = self._stable = self._prev = None
        self._moving_samples = 0

    def update(self, frame: np.ndarray, frame_id: int) -> None:
        """Wołane na każdej klatce (wielokrotne wywołanie dla tej samej klatki nic nie robi)."""
        if frame_id == self._last_frame_id:
            return
        self._last_frame_id = frame_id
        if self.array is None:
            self.array = self._base_mask(*frame.shape[:2])
        if not self.finished and frame_id % self.sample_every == 0:
            self._accumulate(frame)
            if self._moving_samples >= self.osd_cfg["min_moving_samples"] or frame_id >= self.max_frames:
                self._finish_osd()

    def contains(self, box: Box) -> bool:
        """Czy środek ramki leży w obszarze pomijanym?"""
        if self.array is None:
            return False
        h, w = self.array.shape
        cx, cy = box.center
        return bool(self.array[min(int(cy), h - 1), min(int(cx), w - 1)])

    def _base_mask(self, h: int, w: int) -> np.ndarray:
        """Pas dolny + prostokąty z configu."""
        mask = np.zeros((h, w), np.uint8)
        if not self.cfg["enabled"]:
            return mask
        mask[int(h * (1 - self.cfg["bottom_fraction"])):, :] = 255
        for x0, y0, x1, y1 in self.cfg.get("rects") or []:
            mask[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
        return mask

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        """Analiza OSD na zmniejszonej klatce (szybko)."""
        h = self.osd_cfg["analysis_height"]
        scale = h / frame.shape[0]
        return cv2.cvtColor(cv2.resize(frame, (max(1, int(frame.shape[1] * scale)), h),
                                       interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    def _accumulate(self, frame: np.ndarray) -> None:
        """Zlicza: czy piksel ma krawędź (tekst) i czy jest nieruchomy, gdy scena się rusza."""
        gray = self._small_gray(frame)
        if self._prev is None:
            self._prev = gray
            self._edges = np.zeros(gray.shape, np.float32)
            self._stable = np.zeros(gray.shape, np.float32)
            return
        changed = cv2.absdiff(gray, self._prev) > self.osd_cfg["static_diff"]
        self._prev = gray
        if changed.mean() < self.osd_cfg["min_scene_motion"]:
            return                                  # auto stoi – nie da się odróżnić OSD od sceny
        edges = np.abs(cv2.Laplacian(gray, cv2.CV_16S)) > self.osd_cfg["edge_threshold"]
        self._edges += edges
        self._stable += ~changed
        self._moving_samples += 1

    def _finish_osd(self) -> None:
        """Piksele „zawsze krawędź i zawsze nieruchome” -> bloki tekstu -> prostokąty w masce."""
        self.finished = True
        if self._moving_samples < self.osd_cfg["min_moving_samples"]:
            log.info("Auto-OSD: za mało ruchu w pierwszych sekundach – pomijam (zostaje maska z configu)")
            return
        n = self._moving_samples
        candidate = ((self._edges / n >= self.osd_cfg["min_edge_ratio"]) &
                     (self._stable / n >= self.osd_cfg["min_stable_ratio"])).astype(np.uint8) * 255
        self.osd_boxes = self._text_blocks(candidate)
        h, w = self.array.shape
        sx, sy = w / candidate.shape[1], h / candidate.shape[0]
        for box in self.osd_boxes:
            x0, y0, x1, y1 = box.scale(sx, sy).clip(w, h).to_int()
            self.array[y0:y1, x0:x1] = 255
        self.osd_boxes = [b.scale(sx, sy).clip(w, h) for b in self.osd_boxes]
        log.info("Auto-OSD: %d obszarów %s", len(self.osd_boxes), [b.to_list(0) for b in self.osd_boxes])

    def _text_blocks(self, candidate: np.ndarray) -> list[Box]:
        """Łączy znaki w bloki (domknięcie poziome), odrzuca za duże i leżące daleko od krawędzi kadru."""
        h, w = candidate.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(w * 0.03)), max(3, int(h * 0.02))))
        blocks = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(blocks)
        border, margin = self.osd_cfg["border_fraction"], self.osd_cfg["margin_fraction"]
        result = []
        for x, y, bw, bh, area in stats[1:count]:
            near_edge = y < border * h or y + bh > (1 - border) * h
            if near_edge and area >= self.osd_cfg["min_area_fraction"] * h * w and \
                    bw * bh <= self.osd_cfg["max_area_fraction"] * h * w:
                result.append(Box.from_xywh(x, y, bw, bh).expand(margin, margin, margin * 2, margin * 2))
        return result
