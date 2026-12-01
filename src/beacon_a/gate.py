"""Etap 1a – FastPixelGate: tania bramka odrzucająca klatki bez nagłych błysków koloru.

Mapy nadmiaru koloru (uint8, arytmetyka nasycająca) porównywane z klatką sprzed
`history_offset` klatek:  blue = B−R,  red = R−max(G,B),  amber = min(R−B, G−B).
Licznik podtrzymania trzyma Etap 2 aktywny w ciemnych przerwach stroboskopu.
"""
from __future__ import annotations

import cv2
import numpy as np

_CHANNELS = 3          # B, G, R
_MAP_COUNT = 3         # niebieski, czerwony, pomarańczowy nadmiar koloru
_MASK_ON = 255


class FastPixelGate:
    """Zwraca True, gdy Etap 2 ma pracować (błysk albo aktywne podtrzymanie)."""

    __slots__ = ("history_offset", "hold_frames", "jump_thr", "v_min", "min_pixels",
                 "_ring", "_h", "_hist", "_chan", "_t1", "_t2", "_vmask", "_jump", "_jmax",
                 "_n", "_hold", "last_flash_px")

    def __init__(self, roi_h: int, roi_w: int, history_offset: int, hold_frames: int,
                 jump_thr: int, v_min: int, min_pixels: int) -> None:
        self.history_offset = max(1, int(history_offset))
        self.hold_frames = max(0, int(hold_frames))
        self.jump_thr, self.v_min, self.min_pixels = int(jump_thr), int(v_min), int(min_pixels)
        self._ring = self.history_offset + 1
        self._h = roi_h
        self._hist = np.zeros((self._ring, _MAP_COUNT * roi_h, roi_w), np.uint8)
        self._chan = [np.empty((roi_h, roi_w), np.uint8) for _ in range(_CHANNELS)]
        self._t1, self._t2, self._vmask, self._jmax = (np.empty((roi_h, roi_w), np.uint8) for _ in range(4))
        self._jump = np.empty((_MAP_COUNT * roi_h, roi_w), np.uint8)
        self._n = self._hold = self.last_flash_px = 0

    def step(self, roi_bgr: np.ndarray, extra_flash: bool = False) -> bool:
        """Przetwarza klatkę pasa roboczego; True = przepuść do Etapu 2.

        [white-flash] `extra_flash` = błysk wykryty inną ścieżką (białe błyski z WhiteFlashMap).
        """
        cur = self._hist[self._n % self._ring]
        self._color_excess(roi_bgr, cur)
        flash = False
        if self._n >= self.history_offset:
            past = self._hist[(self._n + 1) % self._ring]       # klatka n − history_offset
            flash = self._count_jumps(cur, past) >= self.min_pixels
        self._n += 1
        return self._apply_hold(flash or extra_flash)

    def _color_excess(self, roi_bgr: np.ndarray, cur: np.ndarray) -> None:
        """Trzy mapy nadmiaru koloru zapisane pionowo w jednym buforze `cur`."""
        h, (b, g, r), t1, t2 = self._h, self._chan, self._t1, self._t2
        for i, ch in enumerate(self._chan):
            cv2.extractChannel(roi_bgr, i, ch)
        cv2.subtract(b, r, dst=cur[:h])
        cv2.max(g, b, dst=t1)
        cv2.subtract(r, t1, dst=cur[h:2 * h])
        cv2.subtract(r, b, dst=t1)
        cv2.subtract(g, b, dst=t2)
        cv2.min(t1, t2, dst=cur[2 * h:])

    def _count_jumps(self, cur: np.ndarray, past: np.ndarray) -> int:
        """Liczba JASNYCH pikseli, w których nadmiar koloru wzrósł o więcej niż jump_thr."""
        h, jump, jmax, (b, g, r) = self._h, self._jump, self._jmax, self._chan
        cv2.subtract(cur, past, dst=jump)                         # tylko wzrosty
        cv2.max(jump[:h], jump[h:2 * h], dst=jmax)
        cv2.max(jmax, jump[2 * h:], dst=jmax)
        cv2.threshold(jmax, self.jump_thr, _MASK_ON, cv2.THRESH_BINARY, dst=jmax)
        cv2.max(b, g, dst=self._t1)
        cv2.max(self._t1, r, dst=self._t1)                        # V = max(B, G, R)
        cv2.threshold(self._t1, self.v_min - 1, _MASK_ON, cv2.THRESH_BINARY, dst=self._vmask)
        cv2.bitwise_and(jmax, self._vmask, dst=jmax)
        self.last_flash_px = cv2.countNonZero(jmax)
        return self.last_flash_px

    def _apply_hold(self, flash: bool) -> bool:
        """Błysk odnawia licznik; bez błysku licznik maleje do zera."""
        if flash:
            self._hold = self.hold_frames
            return True
        if self._hold > 0:
            self._hold -= 1
            return True
        return False
