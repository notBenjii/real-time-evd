"""[white-flash] Etap 1c – mapa białych (prześwietlonych) błysków.

W dzień i z daleka koguty w nagraniu robią się w dużej mierze BIAŁE: skok jasności jest duży,
a nadmiar koloru prawie żaden – kanały blue/red/amber ich nie widzą.

Piksel jest „białym błyskiem”, gdy:
  * jest jasny (V ≥ white_v_min) i mało nasycony (S ≤ white_s_max),
  * jest jaśniejszy od WOLNEGO tła o ≥ white_delta (tło dogania jasność powoli, spada od razu),
  * w jego otoczeniu 3×3 zapalał się WIELOKROTNIE w ostatnim czasie (licznik zapaleń z zanikiem
    white_repeat_decay na klatkę ≥ white_repeat_min). Jadące białe auto rozjaśnia piksel raz,
    lampa – wiele razy w tym samym miejscu.

Maska liczona raz na klatkę (także gdy bramka jest zamknięta – tło i licznik muszą być ciągłe);
korzysta z niej bramka (Etap 1) i detektor plam (kolor WHITE w Etapie 2).
"""
from __future__ import annotations

import cv2
import numpy as np

from .pre_ai_config import PreAIConfig

_MASK_ON = 255
_NEIGHBOURHOOD = 3


class WhiteFlashMap:
    """Wolne tło V + licznik powtórzonych zapaleń per piksel → maska białych błysków."""

    __slots__ = ("cfg", "mask", "_hsv", "_v", "_s", "_bg", "_bg8", "_raw", "_prev", "_on", "_tmp",
                 "_cnt", "_k", "_ready")

    def __init__(self, roi_h: int, roi_w: int, cfg: PreAIConfig) -> None:
        shp = (roi_h, roi_w)
        self.cfg = cfg
        self._hsv = np.empty((roi_h, roi_w, 3), np.uint8)
        self.mask, self._v, self._s, self._bg8, self._raw, self._prev, self._on, self._tmp = (
            np.zeros(shp, np.uint8) for _ in range(8))
        self._bg = np.zeros(shp, np.float32)
        self._cnt = np.zeros(shp, np.float32)
        self._k = cv2.getStructuringElement(cv2.MORPH_RECT, (_NEIGHBOURHOOD, _NEIGHBOURHOOD))
        self._ready = False

    def update(self, roi_bgr: np.ndarray) -> int:
        """Aktualizuje maskę dla klatki pasa roboczego; zwraca liczbę pikseli białych błysków."""
        cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV, dst=self._hsv)
        cv2.extractChannel(self._hsv, 2, self._v)
        cv2.extractChannel(self._hsv, 1, self._s)
        if not self._ready:
            self._bg[:] = self._v
            self._ready = True
        self._bright_above_bg()
        self._count_repeats()
        cv2.compare(self._cnt, self.cfg.white_repeat_min * _MASK_ON, cv2.CMP_GE, dst=self._tmp)   # licznik w jednostkach 255
        cv2.bitwise_and(self._raw, self._tmp, dst=self.mask)
        np.copyto(self._prev, self._raw)
        cv2.accumulateWeighted(self._v, self._bg, self.cfg.white_bg_alpha)   # powoli w górę…
        np.minimum(self._bg, self._v, out=self._bg)                            # …od razu w dół
        return cv2.countNonZero(self.mask)

    def _bright_above_bg(self) -> None:
        """_raw = V ≥ v_min ∧ S ≤ s_max ∧ V − tło ≥ delta."""
        cfg, raw, tmp = self.cfg, self._raw, self._tmp
        cv2.convertScaleAbs(self._bg, dst=self._bg8)
        cv2.subtract(self._v, self._bg8, dst=raw)
        cv2.threshold(raw, cfg.white_delta - 1, _MASK_ON, cv2.THRESH_BINARY, dst=raw)
        cv2.threshold(self._v, cfg.white_v_min - 1, _MASK_ON, cv2.THRESH_BINARY, dst=tmp)
        cv2.bitwise_and(raw, tmp, dst=raw)
        cv2.threshold(self._s, cfg.white_s_max, _MASK_ON, cv2.THRESH_BINARY_INV, dst=tmp)
        cv2.bitwise_and(raw, tmp, dst=raw)

    def _count_repeats(self) -> None:
        """Zapalenie = piksel jasny teraz, a w poprzedniej klatce ciemny w otoczeniu 3×3."""
        on, tmp = self._on, self._tmp
        cv2.dilate(self._prev, self._k, dst=tmp)
        cv2.bitwise_not(tmp, dst=tmp)
        cv2.bitwise_and(self._raw, tmp, dst=on)
        cv2.dilate(on, self._k, dst=on)
        self._cnt *= self.cfg.white_repeat_decay
        cv2.accumulate(on, self._cnt)                    # +255 za każde zapalenie (bez alokacji)
