"""
contracts.py — kontrakty danych modułu Pre-AI (wyłącznie RAM, zero serializacji, zero I/O).

To jest jedyny "publiczny" format danych, który dostaje zewnętrzny skrypt zespołu:
  * `CandidatePacket.get_roi_crop()` zwraca WIDOK (view) klatki `frame_bgr` — zero kopiowania,
  * `CandidatePacket.crop_xyxy_to_frame()` przelicza bbox z wycinka na pełny kadr.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

LightColor = Literal["blue", "red", "amber", "white"]
LightCategory = Literal["emergency_high", "amber_bonus"]
LightMode = Literal["night", "dusk", "day"]

COLOR_NAMES: tuple[LightColor, ...] = ("blue", "red", "amber", "white")
COLOR_CATEGORY: dict[str, LightCategory] = {
    "blue": "emergency_high",
    "red": "emergency_high",
    "amber": "amber_bonus",
    "white": "emergency_high",          # [white-flash] prześwietlony kogut (waga: color_frame_weight.white)
}
GRID_ROWS, GRID_COLS = 9, 16                   # spatial_prob_grid: strefy kadru (wiersze x kolumny)


# --------------------------------------------------------------------------- #
#  LightTrack — migawka (snapshot) jednej ścieżki światła
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class LightTrack:
    track_id: int
    color: LightColor
    category: LightCategory
    # Pozycja/rozmiar znormalizowane do PEŁNEGO kadru [0, 1]
    cx_norm: float
    cy_norm: float
    w_norm: float
    h_norm: float
    # Prędkość własna (po kompensacji ruchu kamery), piksele bufora roboczego / klatkę
    dx: float
    dy: float
    # Analiza migotania
    hz: float                  # częstotliwość użyta do oceny (FFT / półokresy / obwiednia wielobłysku)
    fft_hz: float              # dominująca częstotliwość widma
    spectral_purity: float     # 0..1 — udział energii wokół piku w paśmie stroboskopu
    spectral_snr: float        # energia piku / energia reszty widma
    is_multi_flash: bool       # double/triple flash LED
    crest_factor: float        # szczyt / średnia jasność w oknie
    halo_saturation: float     # średnie nasycenie poświaty (0..255)
    halo_value: float          # średnia jasność V poświaty (0..255) — lampa świeci, lakier odbija
    halo_isolation: float      # 0..1 — 1 = zwarta plama, 0 = otoczona tym samym kolorem (niebo, dach)
    duty_cycle: float          # ułamek okna, w którym światło świeci
    motion_coherence: float    # 0..1 — spójność ruchu z predykcją
    # Relacje między trackami
    is_paired_lightbar: bool   # należy do grupy belki dachowej
    lightbar_group_id: int     # -1 = brak grupy
    wigwag_corr: float         # najniższa korelacja Pearsona z sąsiadem w rzędzie (<0 = przeciwfaza)
    is_reflection: bool        # odbicie (mokry asfalt / maska) — wkład do frame_probability = 0
    # Wynik
    track_prob: float          # 0..1
    age_frames: int
    hits: int
    missed_frames: int
    # [motion-verify] weryfikacja ruchu błysków (domyślne – zgodność wstecz z istniejącym kodem)
    flash_count: int = 0               # liczba błysków (zapaleń) w oknie toru
    path_rms_px: float = 0.0           # RMS odchyłki zapalonych pozycji od prostej (px bufora roboczego)
    motion_verification: float = 1.0  # 0..1 – mnożnik track_prob (1 = spójny ruch/postój, wiele błysków)

    @property
    def bbox_norm(self) -> tuple[float, float, float, float]:
        hw, hh = 0.5 * self.w_norm, 0.5 * self.h_norm
        return (self.cx_norm - hw, self.cy_norm - hh, self.cx_norm + hw, self.cy_norm + hh)


# --------------------------------------------------------------------------- #
#  CandidatePacket — obiekt przekazywany do zewnętrznego modelu
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CandidatePacket:
    frame_idx: int
    pts_sec: float
    frame_bgr: np.ndarray                                  # (H, W, 3) uint8 BGR, natywna rozdzielczość
    frame_probability: float                               # 0..1
    emergency_score: float                                 # składowa niebiesko/czerwona
    amber_score: float                                     # składowa bonusowa (pomarańczowa)
    active_event_id: int
    recommended_roi_norm: tuple[float, float, float, float]    # (x1, y1, x2, y2) w [0,1]; kwadrat w px
    roi_px: tuple[int, int, int, int]                      # to samo w natywnych pikselach
    tracks: tuple[LightTrack, ...]
    spatial_prob_grid: np.ndarray                          # (9, 16) float32 — mapa uwagi
    mean_luma: float = 0.0                                 # średnia jasność pasa roboczego (0..255)
    light_mode: LightMode = "dusk"
    ego_dx: float = 0.0                                    # globalny ruch kamery (px roboczych / klatkę)
    ego_dy: float = 0.0
    stage1_ms: float = 0.0
    stage2_ms: float = 0.0
    created_ts: float = field(default_factory=time.perf_counter)

    # -- zgodność wsteczna ----------------------------------------------------- #
    @property
    def native_frame(self) -> np.ndarray:
        return self.frame_bgr

    @property
    def native_size(self) -> tuple[int, int]:
        h, w = self.frame_bgr.shape[:2]
        return w, h

    @property
    def timestamp_ms(self) -> int:
        return int(round(self.pts_sec * 1000.0))

    def get_roi_crop(self) -> np.ndarray:
        """Kwadratowy wycinek dla modelu jako WIDOK NumPy (bez kopiowania pamięci)."""
        x1, y1, x2, y2 = self.roi_px
        return self.frame_bgr[y1:y2, x1:x2]

    def crop_xyxy_to_frame(self, x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
        """Przelicza bbox ze współrzędnych wycinka (get_roi_crop) na współrzędne pełnego kadru."""
        ox, oy, ex, ey = self.roi_px
        fx1 = int(round(min(max(x1 + ox, ox), ex)))
        fy1 = int(round(min(max(y1 + oy, oy), ey)))
        fx2 = int(round(min(max(x2 + ox, ox), ex)))
        fy2 = int(round(min(max(y2 + oy, oy), ey)))
        return fx1, fy1, fx2, fy2

    def dominant_color(self) -> tuple[str, float]:
        """(kolor o największej sumie track_prob bez odbić, Hz najsilniejszego tracka tego koloru)."""
        score: dict[str, float] = {}
        best: dict[str, LightTrack] = {}
        for t in self.tracks:
            if t.is_reflection:
                continue
            score[t.color] = score.get(t.color, 0.0) + t.track_prob
            if t.color not in best or t.track_prob > best[t.color].track_prob:
                best[t.color] = t
        if not score:
            return "-", 0.0
        color = max(score, key=score.__getitem__)
        return color, best[color].hz


# --------------------------------------------------------------------------- #
#  RealtimePeakBuffer — nieblokujący, nadpisujący bufor "najlepszej świeżej" klatki
# --------------------------------------------------------------------------- #
class RealtimePeakBuffer:
    """
    Producent NIGDY nie czeka: `deque(maxlen)` nadpisuje najstarszy pakiet.
    `pop_best_latest()` zwraca pakiet o NAJWYŻSZYM `frame_probability` (szczyt błysku),
    odrzuca starsze od niego; nowsze zostają na kolejne wywołanie.
    """

    __slots__ = ("_items", "_cond", "_closed", "pushed", "overwritten", "popped", "discarded")

    def __init__(self, maxlen: int = 3) -> None:
        self._items: deque[CandidatePacket] = deque(maxlen=maxlen)
        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self.pushed = 0
        self.overwritten = 0
        self.popped = 0
        self.discarded = 0

    def push(self, packet: CandidatePacket) -> None:
        with self._cond:
            if self._closed:
                return
            if len(self._items) == self._items.maxlen:
                self.overwritten += 1
            self._items.append(packet)
            self.pushed += 1
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _ready(self) -> bool:
        return bool(self._items) or self._closed

    def pop_best_latest(self, timeout: float | None = None) -> CandidatePacket | None:
        with self._cond:
            if not self._items and not self._closed:
                self._cond.wait_for(self._ready, timeout)
            items = self._items
            if not items:
                return None
            best_i, best_p = 0, -1.0
            for i, pkt in enumerate(items):
                if pkt.frame_probability >= best_p:   # ">=" → przy remisie świeższy
                    best_i, best_p = i, pkt.frame_probability
            for _ in range(best_i):
                items.popleft()
                self.discarded += 1
            self.popped += 1
            return items.popleft()

    @property
    def closed(self) -> bool:
        return self._closed

    def is_drained(self) -> bool:
        with self._cond:
            return self._closed and not self._items

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)
