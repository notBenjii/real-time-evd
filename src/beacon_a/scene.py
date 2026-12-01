"""Etap 1b – SceneAnalyzer: średnia jasność (tryb noc/zmierzch/dzień) i ruch własny kamery.

Co klatkę (tanio): zmniejszona szarość pasa roboczego → mean_luma (EMA + histereza) i bufor
do korelacji fazowej. Na żądanie Etapu 2: `cv2.phaseCorrelate(prev, cur)` = ruch treści t−1 → t.
"""
from __future__ import annotations

import cv2
import numpy as np

from .pre_ai_config import DAY, DUSK, NIGHT, PreAIConfig

_MIN_SIDE_PX = 32      # korelacja fazowa potrzebuje sensownego rozmiaru


class SceneAnalyzer:
    """Śledzi oświetlenie sceny i globalne przesunięcie obrazu między klatkami."""

    def __init__(self, roi_h: int, roi_w: int, cfg: PreAIConfig) -> None:
        self.cfg = cfg
        ds = max(1, cfg.ego_downscale)
        self.sw, self.sh = max(_MIN_SIDE_PX, roi_w // ds), max(_MIN_SIDE_PX, roi_h // ds)
        self.sx, self.sy = roi_w / self.sw, roi_h / self.sh
        self._small = np.empty((self.sh, self.sw, 3), np.uint8)
        self._gray = np.empty((self.sh, self.sw), np.uint8)
        self._f = (np.zeros((self.sh, self.sw), np.float32), np.zeros((self.sh, self.sw), np.float32))
        self._win = cv2.createHanningWindow((self.sw, self.sh), cv2.CV_32F)
        self._cur = self._frames = 0
        self.mean_luma = 0.0
        self.luma_ema: float | None = None
        self.mode = DUSK

    def observe(self, roi_bgr: np.ndarray) -> None:
        """Aktualizuje bufor szarości, mean_luma i tryb oświetlenia."""
        cv2.resize(roi_bgr, (self.sw, self.sh), dst=self._small, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._small, cv2.COLOR_BGR2GRAY, dst=self._gray)
        self._cur ^= 1
        np.copyto(self._f[self._cur], self._gray, casting="unsafe")
        self._frames += 1
        self.mean_luma = cv2.mean(self._gray)[0]
        a = self.cfg.luma_ema_alpha
        prev = self.mean_luma if self.luma_ema is None else self.luma_ema
        self.luma_ema = (1 - a) * prev + a * self.mean_luma
        self.mode = self._classify(self.luma_ema)

    def _classify(self, e: float) -> str:
        """Tryb z histerezą – unika przełączania w tę i z powrotem przy granicy progu."""
        lo, hi, h = self.cfg.luma_night, self.cfg.luma_day, self.cfg.luma_hysteresis
        if self.mode == NIGHT:
            return NIGHT if e < lo + h else (DAY if e > hi else DUSK)
        if self.mode == DAY:
            return DAY if e > hi - h else (NIGHT if e < lo else DUSK)
        return NIGHT if e < lo else (DAY if e > hi else DUSK)

    def ego_shift(self) -> tuple[float, float]:
        """(dx, dy) w pikselach bufora roboczego; (0, 0), gdy dopasowanie niepewne."""
        if self._frames < 2:
            return 0.0, 0.0
        prev, cur = self._f[self._cur ^ 1], self._f[self._cur]
        (dx, dy), resp = cv2.phaseCorrelate(prev, cur, self._win)
        lim = self.cfg.ego_max_shift_frac
        if resp < self.cfg.ego_min_response or abs(dx) > lim * self.sw or abs(dy) > lim * self.sh:
            return 0.0, 0.0                                     # noc, jednolite tło
        dx, dy = dx * self.sx, dy * self.sy
        if abs(complex(dx, dy)) < self.cfg.ego_deadzone_px:
            return 0.0, 0.0                                     # np. auto przejeżdża przez statyczny kadr
        return dx, dy
