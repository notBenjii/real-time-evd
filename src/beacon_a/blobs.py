"""Etap 2a – detekcja plam Core+Halo w HSV z progami zależnymi od oświetlenia.

Core = prześwietlony biały rdzeń diody, Halo = nasycona poświata w jego sąsiedztwie.
Dodatkowo „silne” plamy bez rdzenia (dzień, duża odległość). Każda plama dostaje cechy:
nasycenie i jasność poświaty, obecność rdzenia oraz izolację (ile tego koloru jest wokół).
[white-flash] Kolor WHITE: maska z WhiteFlashMap (white_flash.py) przekazywana do prepare().
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pre_ai_config import AMBER, BLUE, COLORS, DAY, DUSK, NIGHT, RED, WHITE, PreAIConfig

HSV_H_MAX = 180        # zakres odcienia w OpenCV
HSV_MAX = 255
_MASK_ON = 255


@dataclass(slots=True)
class ModeParams:
    """Progi HSV dla jednego trybu oświetlenia."""

    core_lo: np.ndarray
    core_hi: np.ndarray
    ranges: dict          # kolor -> [(halo_lo, halo_hi, strong_lo, strong_hi), …]
    min_area: dict        # kolor -> minimalne pole plamy [px]


@dataclass(slots=True)
class Detection:
    """Plama w jednej klatce (współrzędne pasa roboczego)."""

    x: float              # środek
    y: float
    w: int
    h: int
    sat: float            # średnie nasycenie poświaty
    val: float            # średnia jasność V poświaty
    has_core: bool
    bg: float             # udział koloru poświaty w pierścieniu wokół (0 = izolowana)


def _hsv(h: int, s: int, v: int) -> np.ndarray:
    return np.array([h, s, v], np.uint8)


def _color_ranges(cfg: PreAIConfig, halo_s: int, halo_v: int, strong_s: int, strong_v: int,
                  blue_s: tuple[int, int] | None = None) -> dict:
    """Zakresy halo i „silnych” plam per kolor; `blue_s` = własne (halo_s, strong_s) dla niebieskiego."""
    hues = {BLUE: (cfg.blue_hue,), RED: tuple(cfg.red_hue), AMBER: (cfg.amber_hue,)}
    out = {}
    for c, hs in hues.items():
        hs_c, ss_c = blue_s if (c == BLUE and blue_s) else (halo_s, strong_s)
        out[c] = [(_hsv(h0, hs_c, halo_v), _hsv(h1, HSV_MAX, HSV_MAX),
                   _hsv(h0, ss_c, strong_v), _hsv(h1, HSV_MAX, HSV_MAX)) for h0, h1 in hs]
    return out


def _areas(base: int, white: int, blue: int | None = None) -> dict:
    """Minimalne pole plamy per kolor (niebieski może mieć własne; [white-flash] biały – własne)."""
    return {BLUE: base if blue is None else blue, RED: base, AMBER: base, WHITE: white}


def build_mode_params(cfg: PreAIConfig) -> dict[str, ModeParams]:
    """Noc: ostrzej (rozlewające się latarnie); dzień: dopuszcza małe plamy bez rdzenia."""
    def core(v: int, s: int) -> tuple[np.ndarray, np.ndarray]:
        return _hsv(0, 0, v), _hsv(HSV_H_MAX, s, HSV_MAX)

    night = _color_ranges(cfg, cfg.night_halo_s_min, cfg.night_halo_v_min,
                          cfg.night_strong_s_min, cfg.night_strong_v_min)
    dusk = _color_ranges(cfg, cfg.halo_s_min, cfg.halo_v_min, cfg.strong_s_min, cfg.strong_v_min)
    day = _color_ranges(cfg, cfg.halo_s_min, cfg.halo_v_min, cfg.day_strong_s_min, cfg.day_strong_v_min,
                        blue_s=(cfg.day_blue_halo_s_min, cfg.day_blue_strong_s_min))
    return {
        NIGHT: ModeParams(*core(cfg.night_core_v_min, cfg.night_core_s_max), night,
                          _areas(cfg.night_min_blob_area, cfg.white_min_blob_area)),
        DUSK: ModeParams(*core(cfg.core_v_min, cfg.core_s_max), dusk, _areas(cfg.min_blob_area, cfg.white_min_blob_area)),
        DAY: ModeParams(*core(cfg.core_v_min, cfg.core_s_max), day,
                        _areas(cfg.day_min_blob_area, cfg.white_min_blob_area, cfg.day_blue_min_blob_area)),
    }


class BlobDetector:
    """Prealokowane maski HSV pasa roboczego + ekstrakcja plam per kolor."""

    def __init__(self, roi_h: int, roi_w: int, cfg: PreAIConfig) -> None:
        self.cfg, self.h, self.w = cfg, roi_h, roi_w
        shp = (roi_h, roi_w)
        self.hsv = np.empty((roi_h, roi_w, 3), np.uint8)
        self.core = np.empty(shp, np.uint8)
        self.halo = np.zeros((len(COLORS), roi_h, roi_w), np.uint8)

        self._core_d, self._strong, self._det, self._tmp = (np.empty(shp, np.uint8) for _ in range(4))
        k = cfg.core_dilate_px
        self._k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        self._k_join = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.blob_join_px, cfg.blob_join_px))
        self._modes = build_mode_params(cfg)
        self._mp = self._modes[DUSK]
        self.max_area = max(cfg.min_max_blob_area_px, int(cfg.max_blob_area_frac * roi_h * roi_w))

    def prepare(self, roi_bgr: np.ndarray, light_mode: str, white_mask: np.ndarray | None = None) -> None:
        """HSV + maska rdzeni dla bieżącej klatki (raz na klatkę, przed detect)."""
        self._mp = self._modes.get(light_mode, self._modes[DUSK])
        cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV, dst=self.hsv)
        cv2.inRange(self.hsv, self._mp.core_lo, self._mp.core_hi, dst=self.core)
        cv2.dilate(self.core, self._k_core, dst=self._core_d)
        if white_mask is not None:                       # [white-flash] maska z WhiteFlashMap
            np.copyto(self.halo[WHITE], white_mask)

    def detect(self, c: int) -> list[Detection]:
        """Plamy koloru `c` w bieżącej klatce."""
        self._build_masks(c)
        return [d for r in self._rects() if (d := self._measure(c, *r)) is not None]

    def _build_masks(self, c: int) -> None:
        """halo[c] = nasycona poświata; det = (halo ∩ okolica rdzenia) ∪ silne plamy."""
        if c == WHITE:                                   # [white-flash] maska gotowa z prepare()
            cv2.dilate(self.halo[WHITE], self._k_join, dst=self._det)
            return
        halo, strong, tmp = self.halo[c], self._strong, self._tmp
        for i, (lo, hi, slo, shi) in enumerate(self._mp.ranges[c]):
            cv2.inRange(self.hsv, lo, hi, dst=halo if i == 0 else tmp)
            if i:
                cv2.bitwise_or(halo, tmp, dst=halo)
            cv2.inRange(self.hsv, slo, shi, dst=strong if i == 0 else tmp)
            if i:
                cv2.bitwise_or(strong, tmp, dst=strong)
        cv2.bitwise_and(halo, self._core_d, dst=self._det)
        cv2.bitwise_or(self._det, strong, dst=self._det)
        cv2.dilate(self._det, self._k_join, dst=self._det)

    def _rects(self) -> list[tuple[int, int, int, int]]:
        """Prostokąty konturów; przy nadmiarze tylko największe (ograniczony koszt)."""
        contours, _ = cv2.findContours(self._det, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rects = [cv2.boundingRect(cn) for cn in contours]
        if len(rects) > self.cfg.max_dets_per_color:
            rects.sort(key=lambda r: r[2] * r[3], reverse=True)
            rects = rects[: self.cfg.max_dets_per_color]
        return rects

    def _measure(self, c: int, x: int, y: int, w: int, h: int) -> Detection | None:
        """Cechy plamy; None, gdy rozmiar/kształt odpada albo brak poświaty."""
        a, aspect = w * h, self.cfg.max_blob_aspect
        if not self._mp.min_area[c] <= a <= self.max_area or w > aspect * h or h > aspect * w:
            return None
        if c == WHITE and self._colored_near(x, y, w, h):
            return None                                  # [white-flash] rdzeń kolorowej lampy – ma już swój tor
        halo_box = self.halo[c][y:y + h, x:x + w]
        halo_in = cv2.countNonZero(halo_box)
        if halo_in == 0:
            return None
        _, sat, val, _ = cv2.mean(self.hsv[y:y + h, x:x + w], mask=halo_box)
        has_core = cv2.countNonZero(self.core[y:y + h, x:x + w]) > 0
        bg = self._ring_ratio(self.halo[c], x, y, w, h, halo_in)
        return Detection(x + 0.5 * w, y + 0.5 * h, w, h, sat, val, has_core, bg)

    def _colored_near(self, x: int, y: int, w: int, h: int) -> bool:
        """[white-flash] Nasycona poświata (niebieska/czerwona/pomarańczowa) w otoczeniu plamy."""
        pad = self.cfg.core_dilate_px
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(self.w, x + w + pad), min(self.h, y + h + pad)
        return any(cv2.countNonZero(self.halo[c][y0:y1, x0:x1]) > 0 for c in (BLUE, RED, AMBER))

    def _ring_ratio(self, halo: np.ndarray, x: int, y: int, w: int, h: int, halo_in: int) -> float:
        """Izolacja: udział koloru poświaty w pierścieniu wokół plamy (niebo, dach → dużo)."""
        pad = max(self.cfg.iso_ring_min_px, int(self.cfg.iso_ring_mult * max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(self.w, x + w + pad), min(self.h, y + h + pad)
        ring_area = (x1 - x0) * (y1 - y0) - w * h
        if ring_area <= 0:
            return 0.0
        return (cv2.countNonZero(halo[y0:y1, x0:x1]) - halo_in) / ring_area

    def sample(self, c: int, cx: float, cy: float, half_w: int, half_h: int) -> float | None:
        """Jasność toru = udział poświaty + rdzenia w oknie wokół (cx, cy); None = poza pasem."""
        xi, yi = int(cx), int(cy)
        x0, x1 = max(0, xi - half_w), min(self.w, xi + half_w + 1)
        y0, y1 = max(0, yi - half_h), min(self.h, yi + half_h + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        area = (x1 - x0) * (y1 - y0)
        if c == WHITE:                                   # [white-flash] rdzeń = też białe auta → tylko błysk
            return cv2.countNonZero(self.halo[c][y0:y1, x0:x1]) / area
        return (cv2.countNonZero(self.halo[c][y0:y1, x0:x1])
                + cv2.countNonZero(self.core[y0:y1, x0:x1])) / area
