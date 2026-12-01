"""
pre_ai_pipeline.py — autonomiczny, deterministyczny moduł Pre-AI (PyAV + OpenCV + NumPy, zero ML).

Publiczne API dla zewnętrznych skryptów:

    from pre_ai_pipeline import PreAISession, PreAIConfig
    with PreAISession("nagranie.mp4", PreAIConfig()) as session:
        for packet in session:                       # albo: session.get_next_packet(timeout)
            crop = packet.get_roi_crop()             # widok RAM, zero kopii

Kaskada (wątek producenta w tle):

    PyAV decode (C, adaptacyjne skalowanie do 640 px)
        │
        ▼
    Etap 1  FastPixelGate + SceneAnalyzer
            · skoki nadmiaru koloru vs klatka t-k, licznik podtrzymania
            · mean_luma → tryb noc / zmierzch / dzień, bufor szarości do ego-motion
        │  (brak błysku i hold == 0 → continue)
        ▼
    Etap 2  LightBlobTracker
            · globalny ruch kamery (cv2.phaseCorrelate) → kompensacja predykcji tracków
            · Core+Halo w HSV z progami zależnymi od oświetlenia
            · Frequency & Flicker Analyzer: półokresy + FFT (Hann) + czystość widmowa + wielobłyski
            · relacje: odbicia (mokry asfalt/maska), belka dachowa, wig-wag (przeciwfaza)
            · siatka 9x16
        │
        ▼
    Etap 3  zdarzenia, kwadratowy ROI ≥ 640 px, natywna klatka → RealtimePeakBuffer

Moduł NIE zapisuje niczego na dysk.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import av
import cv2
import numpy as np

try:  # w repo: pakiet src.beacon_a; samodzielnie: zwykły import z folderu
    from .contracts import (  # type: ignore[no-redef]
        COLOR_CATEGORY, COLOR_NAMES, CandidatePacket, LightTrack, RealtimePeakBuffer,
    )
except ImportError:
    from contracts import (  # type: ignore[no-redef]
        COLOR_CATEGORY, COLOR_NAMES, CandidatePacket, LightTrack, RealtimePeakBuffer,
    )

__all__ = [
    "PreAISession", "PreAIConfig", "PipelineStats", "PreAIPipeline",
    "CandidatePacket", "LightTrack", "GRID_ROWS", "GRID_COLS", "pre_ai_worker",
]

GRID_ROWS, GRID_COLS = 9, 16
BLUE, RED, AMBER = 0, 1, 2
NIGHT, DUSK, DAY = "night", "dusk", "day"



# =========================================================================== #
#  Konfiguracja i statystyki
# =========================================================================== #
@dataclass(slots=True)
class PreAIConfig:
    # --- dekodowanie / rozdzielczość ---
    max_native_width_no_scale: int = 854
    proc_width: int = 640
    interpolation: str = "AREA"
    roi_y0: float = 0.15                 # odcięcie nieba
    roi_y1: float = 0.72                 # odcięcie maski własnego auta
    # --- Etap 1: bramka ---
    base_fps: float = 30.0
    history_offset_base: int = 3         # przy 30 FPS; skalowane proporcjonalnie do FPS
    hold_seconds: float = 0.6
    gate_jump_thr: int = 55
    gate_v_min: int = 150
    gate_min_px_abs: int = 6
    gate_min_px_frac: float = 4e-5
    # --- Etap 1: oświetlenie ---
    luma_night: float = 65.0
    luma_day: float = 160.0
    luma_hysteresis: float = 6.0
    luma_ema_alpha: float = 0.15
    # --- Etap 2: odcienie (OpenCV H: 0..180) ---
    blue_hue: tuple[int, int] = (107, 135)       # < 107 = cyjan nieba
    red_hue: tuple[tuple[int, int], ...] = ((0, 10), (170, 180))
    amber_hue: tuple[int, int] = (12, 24)
    # --- Etap 2: jasność poświaty (świecąca lampa > odbicie od lakieru) ---
    halo_v_blue: tuple[float, float] = (100.0, 125.0)    # (kara pełna, brak kary)
    halo_v_warm: tuple[float, float] = (140.0, 175.0)    # czerwony / pomarańczowy
    # --- Etap 2: HSV (zmierzch = wartości bazowe) ---
    core_v_min: int = 245
    core_s_max: int = 45
    halo_s_min: int = 110
    halo_v_min: int = 130
    strong_s_min: int = 190
    strong_v_min: int = 200
    min_blob_area: int = 4
    # noc: rozlewające się latarnie/reflektory → ostrzej
    night_core_v_min: int = 252
    night_core_s_max: int = 35
    night_halo_s_min: int = 140
    night_halo_v_min: int = 150
    night_strong_s_min: int = 215
    night_strong_v_min: int = 225
    night_min_blob_area: int = 6
    # dzień: diody często bez białego rdzenia → luźniej dla małych, nasyconych plam
    day_strong_s_min: int = 160
    day_strong_v_min: int = 170
    day_min_blob_area: int = 2
    core_dilate_px: int = 7
    max_blob_area_frac: float = 0.02
    max_blob_aspect: float = 8.0
    max_dets_per_color: int = 24
    # --- Etap 2: ego-motion ---
    ego_motion: bool = True
    ego_downscale: int = 2
    ego_min_response: float = 0.05
    ego_max_shift_frac: float = 0.15
    # --- Etap 2: tracking ---
    track_window_s: float = 0.9          # ~27 klatek przy 30 FPS (okno FFT)
    track_max_miss_s: float = 0.6
    track_miss_grace_s: float = 0.25
    gate_radius_min: float = 18.0
    max_tracks: int = 32
    grid_decay: float = 0.80
    dark_frame_factor: float = 0.75
    # --- Etap 2: Frequency & Flicker Analyzer ---
    fft_min_samples: int = 16
    fft_band_hz: tuple[float, float] = (2.2, 8.0)
    purity_strobe: float = 0.45          # powyżej: ufamy fft_hz
    purity_floor: float = 0.30           # poniżej: widmo płaskie (np. słońce przez drzewa)
    purity_span: float = 0.30
    iso_bg_ok: float = 0.12              # udział koloru poświaty w pierścieniu wokół plamy
    iso_bg_span: float = 0.30
    pair_min_abs_corr: float = 0.45      # belka: wspólny sterownik → krzywe jasności skorelowane (±)
    pair_hz_tol: float = 0.7             # belka / wig-wag: zgodność częstotliwości (Hz)
    pair_hz_rel: float = 0.25            # … lub względnie
    small_blob_px: tuple[float, float] = (2.5, 5.0)   # plamy < 5 px: statystyka niepewna (kompresja)
    multiflash_crest: float = 3.5
    multiflash_env_hz: tuple[float, float] = (2.0, 8.5)
    burst_gap_s: float = 0.12
    # --- Etap 2: relacje ---
    pair_max_dy_frac: float = 0.03       # belka: |dy| < 3% wysokości kadru
    pair_max_dx_frac: float = 0.15
    pair_vel_tol_px: float = 2.0
    lightbar_bonus: float = 0.35
    wigwag_r: float = -0.35
    wigwag_bonus: float = 0.6
    refl_min_dy_frac: float = 0.05
    refl_max_dx_frac: float = 0.04
    refl_hz_tol: float = 0.6
    refl_corr_min: float = 0.6
    # --- Etap 3 ---
    prob_threshold: float = 0.80          # 0.8 oddziela karetkę (0.92) od słońca w drzewach (0.79)
    amber_weight: float = 0.5
    roi_track_min_prob: float = 0.30
    event_gap_s: float = 1.0
    ai_crop_min_side_px: int = 640


@dataclass(slots=True)
class PipelineStats:
    native_w: int = 0
    native_h: int = 0
    proc_w: int = 0
    proc_h: int = 0
    fps: float = 0.0
    scaled: bool = False
    history_offset: int = 0
    hold_frames: int = 0
    frames: int = 0
    stage1_rejected: int = 0
    stage2_frames: int = 0
    packets: int = 0
    events: int = 0
    decode_s: float = 0.0
    convert_s: float = 0.0
    stage1_s: float = 0.0
    stage2_s: float = 0.0
    stage3_s: float = 0.0
    wall_s: float = 0.0
    light_mode_frames: dict = field(default_factory=lambda: {NIGHT: 0, DUSK: 0, DAY: 0})
    mean_luma_sum: float = 0.0
    ego_abs_sum: float = 0.0
    finished: bool = False
    error: str | None = None


# =========================================================================== #
#  Etap 1a — FastPixelGate
# =========================================================================== #
class FastPixelGate:
    """
    Mapy nadmiaru koloru (uint8, arytmetyka nasycająca):
        blue_ex  = B - R
        red_ex   = R - max(G, B)
        amber_ex = min(R - B, G - B)
    porównywane z mapami sprzed `history_offset` klatek. Błysk = dość jasnych pikseli,
    w których nadmiar koloru wzrósł o > jump_thr.
    """

    __slots__ = (
        "history_offset", "hold_frames", "jump_thr", "v_min", "min_pixels",
        "_L", "_h", "_hist", "_b", "_g", "_r", "_t1", "_t2", "_vmask",
        "_jump", "_jmax", "_n", "_hold", "last_flash_px",
    )

    def __init__(self, roi_h: int, roi_w: int, history_offset: int, hold_frames: int,
                 jump_thr: int, v_min: int, min_pixels: int) -> None:
        self.history_offset = max(1, int(history_offset))
        self.hold_frames = max(0, int(hold_frames))
        self.jump_thr = int(jump_thr)
        self.v_min = int(v_min)
        self.min_pixels = int(min_pixels)
        self._L = self.history_offset + 1
        self._h = roi_h
        self._hist = np.zeros((self._L, 3 * roi_h, roi_w), np.uint8)
        self._b, self._g, self._r, self._t1, self._t2, self._vmask, self._jmax = (
            np.empty((roi_h, roi_w), np.uint8) for _ in range(7)
        )
        self._jump = np.empty((3 * roi_h, roi_w), np.uint8)
        self._n = 0
        self._hold = 0
        self.last_flash_px = 0

    def step(self, roi_bgr: np.ndarray) -> bool:
        h = self._h
        b, g, r, t1, t2 = self._b, self._g, self._r, self._t1, self._t2
        cur = self._hist[self._n % self._L]

        cv2.extractChannel(roi_bgr, 0, b)
        cv2.extractChannel(roi_bgr, 1, g)
        cv2.extractChannel(roi_bgr, 2, r)

        cv2.subtract(b, r, dst=cur[:h])
        cv2.max(g, b, dst=t1)
        cv2.subtract(r, t1, dst=cur[h:2 * h])
        cv2.subtract(r, b, dst=t1)
        cv2.subtract(g, b, dst=t2)
        cv2.min(t1, t2, dst=cur[2 * h:])

        flash = False
        if self._n >= self.history_offset:
            past = self._hist[(self._n + 1) % self._L]
            jump, jmax = self._jump, self._jmax
            cv2.subtract(cur, past, dst=jump)
            cv2.max(jump[:h], jump[h:2 * h], dst=jmax)
            cv2.max(jmax, jump[2 * h:], dst=jmax)
            cv2.threshold(jmax, self.jump_thr, 255, cv2.THRESH_BINARY, dst=jmax)
            cv2.max(b, g, dst=t1)
            cv2.max(t1, r, dst=t1)
            cv2.threshold(t1, self.v_min - 1, 255, cv2.THRESH_BINARY, dst=self._vmask)
            cv2.bitwise_and(jmax, self._vmask, dst=jmax)
            self.last_flash_px = cv2.countNonZero(jmax)
            flash = self.last_flash_px >= self.min_pixels

        self._n += 1
        if flash:
            self._hold = self.hold_frames
            return True
        if self._hold > 0:
            self._hold -= 1
            return True
        return False


# =========================================================================== #
#  Etap 1b — SceneAnalyzer (oświetlenie + ego-motion)
# =========================================================================== #
class SceneAnalyzer:
    """
    Co klatkę (tanio, ~0.1 ms): zmniejszona szarość pasa roboczego → mean_luma (EMA + histereza)
    i bufor do korelacji fazowej. Na żądanie Etapu 2: globalne przesunięcie kamery
    `cv2.phaseCorrelate(prev, cur, hann)` (zwraca ruch treści prev → cur).
    """

    def __init__(self, roi_h: int, roi_w: int, cfg: PreAIConfig) -> None:
        self.cfg = cfg
        ds = max(1, cfg.ego_downscale)
        self.sw, self.sh = max(32, roi_w // ds), max(32, roi_h // ds)
        self.sx, self.sy = roi_w / self.sw, roi_h / self.sh
        self._small = np.empty((self.sh, self.sw, 3), np.uint8)
        self._gray = np.empty((self.sh, self.sw), np.uint8)
        self._f = (np.zeros((self.sh, self.sw), np.float32), np.zeros((self.sh, self.sw), np.float32))
        self._cur = 0
        self._frames = 0
        self._win = cv2.createHanningWindow((self.sw, self.sh), cv2.CV_32F)
        self.mean_luma = 0.0
        self.luma_ema = -1.0
        self.mode = DUSK

    def observe(self, roi_bgr: np.ndarray) -> None:
        cv2.resize(roi_bgr, (self.sw, self.sh), dst=self._small, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._small, cv2.COLOR_BGR2GRAY, dst=self._gray)
        self._cur ^= 1
        np.copyto(self._f[self._cur], self._gray, casting="unsafe")
        self._frames += 1
        luma = cv2.mean(self._gray)[0]
        self.mean_luma = luma
        a = self.cfg.luma_ema_alpha
        self.luma_ema = luma if self.luma_ema < 0 else (1 - a) * self.luma_ema + a * luma
        self.mode = self._classify(self.luma_ema)

    def _classify(self, e: float) -> str:
        lo, hi, h = self.cfg.luma_night, self.cfg.luma_day, self.cfg.luma_hysteresis
        if self.mode == NIGHT:
            return NIGHT if e < lo + h else (DAY if e > hi else DUSK)
        if self.mode == DAY:
            return DAY if e > hi - h else (NIGHT if e < lo else DUSK)
        return NIGHT if e < lo else (DAY if e > hi else DUSK)

    def ego_shift(self) -> tuple[float, float, float]:
        """(dx, dy, response) w pikselach bufora roboczego, ruch treści między t-1 i t."""
        if self._frames < 2:
            return 0.0, 0.0, 0.0
        prev, cur = self._f[self._cur ^ 1], self._f[self._cur]
        (dx, dy), resp = cv2.phaseCorrelate(prev, cur, self._win)
        lim = self.cfg.ego_max_shift_frac
        if resp < self.cfg.ego_min_response or abs(dx) > lim * self.sw or abs(dy) > lim * self.sh:
            return 0.0, 0.0, resp                     # brak pewnego dopasowania (noc, jednolite tło)
        return dx * self.sx, dy * self.sy, resp


# =========================================================================== #
#  Etap 2 — LightBlobTracker
# =========================================================================== #
class _TrackState:
    __slots__ = (
        "tid", "color", "x", "y", "w", "h", "dx", "dy",
        "last_sx", "last_sy", "last_obs_frame",
        "ring", "head", "count", "age", "hits", "miss",
        "resid_ema", "sat_ema", "core_hits", "bg_ema", "val_ema",
        "series", "rng", "lit", "hz", "hz_edges", "fft_hz", "purity", "snr", "multi_flash",
        "crest", "duty", "motion", "base_prob", "prob",
        "group", "wigwag_r", "is_reflection",
    )

    def __init__(self, tid: int, color: int, det: tuple, frame_idx: int, window: int,
                 gx: float, gy: float) -> None:
        x, y, w, h, sat, has_core, bg, val = det
        self.tid, self.color = tid, color
        self.x, self.y, self.w, self.h = x, y, float(w), float(h)
        self.dx = self.dy = 0.0
        self.last_sx, self.last_sy, self.last_obs_frame = x - gx, y - gy, frame_idx  # układ stabilizowany
        self.ring = np.zeros(window, np.float32)
        self.head = self.count = self.age = 0
        self.hits = 1
        self.miss = 0
        self.resid_ema = 0.0
        self.sat_ema = sat
        self.bg_ema = bg
        self.val_ema = val
        self.core_hits = int(has_core)
        self.series = self.ring[:0]
        self.rng = self.lit = self.hz = self.hz_edges = self.fft_hz = 0.0
        self.purity = self.snr = self.crest = self.duty = self.motion = 0.0
        self.multi_flash = False
        self.base_prob = self.prob = 0.0
        self.group = -1
        self.wigwag_r = 0.0
        self.is_reflection = False


@dataclass(slots=True)
class _ModeParams:
    core_lo: np.ndarray
    core_hi: np.ndarray
    ranges: dict
    min_area: int


def _freq_score(hz: float, color: int) -> float:
    """Profil częstotliwości: stałe (~0 Hz) i kierunkowskazy (1.2–1.8 Hz) karane."""
    if hz < 0.7:
        return 0.0
    if hz < 1.2:
        return 0.3
    if hz <= 1.8:
        return {BLUE: 0.7, RED: 0.25, AMBER: 0.1}[color]
    if hz < 2.0:
        return 0.6
    if hz <= 12.0:
        return 1.0
    return 0.7


def _pearson(a: np.ndarray, b: np.ndarray, min_len: int = 10) -> float:
    m = min(a.shape[0], b.shape[0])
    if m < min_len:
        return 0.0
    x = a[-m:] - a[-m:].mean()
    y = b[-m:] - b[-m:].mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.dot(x, y)) / den if den > 1e-9 else 0.0


class LightBlobTracker:
    """Core+Halo, tracking z kompensacją ego-motion, analiza migotania, relacje i mapa 9x16."""

    def __init__(self, roi_h: int, roi_w: int, roi_y_offset: int, proc_w: int, proc_h: int,
                 fps: float, cfg: PreAIConfig) -> None:
        self.cfg = cfg
        self.fps = fps
        self.roi_h, self.roi_w = roi_h, roi_w
        self.y_off = roi_y_offset
        self.proc_w, self.proc_h = proc_w, proc_h
        self.window = max(8, int(round(cfg.track_window_s * fps)))
        self.max_miss = max(2, int(round(cfg.track_max_miss_s * fps)))
        self.miss_grace = min(self.max_miss - 1, max(1, int(round(cfg.track_miss_grace_s * fps))))
        self.burst_gap = max(2, int(round(cfg.burst_gap_s * fps)))
        self.max_area = max(64, int(cfg.max_blob_area_frac * roi_h * roi_w))

        shp = (roi_h, roi_w)
        self._hsv = np.empty((roi_h, roi_w, 3), np.uint8)
        self._core = np.empty(shp, np.uint8)
        self._core_d = np.empty(shp, np.uint8)
        self._halo = np.empty((3, roi_h, roi_w), np.uint8)
        self._strong = np.empty(shp, np.uint8)
        self._det = np.empty(shp, np.uint8)
        self._tmp = np.empty(shp, np.uint8)
        self._scratch = np.empty(self.window, np.float32)
        k = cfg.core_dilate_px
        self._k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        self._k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._modes = self._build_modes(cfg)
        self._fft_cache: dict[int, tuple] = {}

        self.spatial_prob_grid = np.zeros((GRID_ROWS, GRID_COLS), np.float32)
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1
        self._last_frame = -1
        self._gx = self._gy = 0.0                 # skumulowany ruch kamery (układ stabilizowany)
        self.p_emergency = 0.0
        self.p_amber = 0.0

    @staticmethod
    def _build_modes(cfg: PreAIConfig) -> dict[str, _ModeParams]:
        hue_ranges = {BLUE: (cfg.blue_hue,), RED: tuple(cfg.red_hue), AMBER: (cfg.amber_hue,)}

        def ranges(hs: int, hv: int, ss: int, sv: int) -> dict:
            return {c: [(np.array([h0, hs, hv], np.uint8), np.array([h1, 255, 255], np.uint8),
                         np.array([h0, ss, sv], np.uint8), np.array([h1, 255, 255], np.uint8))
                        for h0, h1 in hues] for c, hues in hue_ranges.items()}

        def core(v: int, s: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0, 0, v], np.uint8), np.array([180, s, 255], np.uint8)

        return {
            NIGHT: _ModeParams(*core(cfg.night_core_v_min, cfg.night_core_s_max),
                               ranges(cfg.night_halo_s_min, cfg.night_halo_v_min,
                                      cfg.night_strong_s_min, cfg.night_strong_v_min),
                               cfg.night_min_blob_area),
            DUSK: _ModeParams(*core(cfg.core_v_min, cfg.core_s_max),
                              ranges(cfg.halo_s_min, cfg.halo_v_min, cfg.strong_s_min, cfg.strong_v_min),
                              cfg.min_blob_area),
            DAY: _ModeParams(*core(cfg.core_v_min, cfg.core_s_max),
                             ranges(cfg.halo_s_min, cfg.halo_v_min, cfg.day_strong_s_min, cfg.day_strong_v_min),
                             cfg.day_min_blob_area),
        }

    # ------------------------------------------------------------------ #
    def update(self, roi_bgr: np.ndarray, frame_idx: int, ego_dx: float = 0.0, ego_dy: float = 0.0,
               light_mode: str = DUSK) -> float:
        """Przetwarza klatkę, zwraca frame_probability (0..1)."""
        gap = frame_idx - self._last_frame if self._last_frame >= 0 else 1
        if gap > self.max_miss:
            self._tracks.clear()
            self.spatial_prob_grid.fill(0.0)
        else:
            np.multiply(self.spatial_prob_grid, self.cfg.grid_decay ** gap, out=self.spatial_prob_grid)
        self._last_frame = frame_idx
        self._gx += ego_dx
        self._gy += ego_dy

        mp = self._modes.get(light_mode, self._modes[DUSK])
        cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV, dst=self._hsv)
        cv2.inRange(self._hsv, mp.core_lo, mp.core_hi, dst=self._core)
        cv2.dilate(self._core, self._k_core, dst=self._core_d)

        for c in (BLUE, RED, AMBER):
            self._build_color_masks(c, mp)
            dets = self._extract_blobs(c, mp.min_area)
            self._associate(c, dets, frame_idx, ego_dx, ego_dy)

        return self._score_and_aggregate()

    # ------------------------------------------------------------------ #
    def _build_color_masks(self, c: int, mp: _ModeParams) -> None:
        hsv, halo, strong, tmp, det = self._hsv, self._halo[c], self._strong, self._tmp, self._det
        for i, (lo, hi, slo, shi) in enumerate(mp.ranges[c]):
            if i == 0:
                cv2.inRange(hsv, lo, hi, dst=halo)
                cv2.inRange(hsv, slo, shi, dst=strong)
            else:
                cv2.inRange(hsv, lo, hi, dst=tmp)
                cv2.bitwise_or(halo, tmp, dst=halo)
                cv2.inRange(hsv, slo, shi, dst=tmp)
                cv2.bitwise_or(strong, tmp, dst=strong)
        cv2.bitwise_and(halo, self._core_d, dst=det)     # Core+Halo
        cv2.bitwise_or(det, strong, dst=det)             # + silnie nasycone diody bez rdzenia
        cv2.dilate(det, self._k3, dst=det)

    def _extract_blobs(self, c: int, min_area: int) -> list[tuple]:
        contours, _ = cv2.findContours(self._det, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        rects = [cv2.boundingRect(cn) for cn in contours]
        if len(rects) > self.cfg.max_dets_per_color:
            rects.sort(key=lambda r: r[2] * r[3], reverse=True)
            rects = rects[: self.cfg.max_dets_per_color]
        halo, core, hsv = self._halo[c], self._core, self._hsv
        max_aspect = self.cfg.max_blob_aspect
        W, H = self.roi_w, self.roi_h
        dets = []
        for x, y, w, h in rects:
            a = w * h
            if a < min_area or a > self.max_area:
                continue
            if w > max_aspect * h or h > max_aspect * w:
                continue
            halo_box = halo[y:y + h, x:x + w]
            halo_in = cv2.countNonZero(halo_box)
            if halo_in == 0:
                continue
            _, sat, val, _ = cv2.mean(hsv[y:y + h, x:x + w], mask=halo_box)
            has_core = cv2.countNonZero(core[y:y + h, x:x + w]) > 0
            # izolacja: dioda to zwarta plama; niebo / dach / karoseria to duży obszar tego koloru
            pad = max(6, 2 * max(w, h))
            ex0, ey0 = max(0, x - pad), max(0, y - pad)
            ex1, ey1 = min(W, x + w + pad), min(H, y + h + pad)
            ring_area = (ex1 - ex0) * (ey1 - ey0) - a
            bg = ((cv2.countNonZero(halo[ey0:ey1, ex0:ex1]) - halo_in) / ring_area) if ring_area > 0 else 0.0
            dets.append((x + 0.5 * w, y + 0.5 * h, w, h, sat, has_core, bg, val))
        return dets

    def _associate(self, c: int, dets: list[tuple], frame_idx: int, ego_dx: float, ego_dy: float) -> None:
        tracks = [t for t in self._tracks.values() if t.color == c]
        ego_mag = math.hypot(ego_dx, ego_dy)
        pairs = []
        for ti, t in enumerate(tracks):
            px, py = t.x + t.dx + ego_dx, t.y + t.dy + ego_dy        # predykcja z ruchem kamery
            gate = (max(self.cfg.gate_radius_min, 1.5 * max(t.w, t.h))
                    + 0.5 * math.hypot(t.dx, t.dy) + 0.25 * ego_mag)
            for di, d in enumerate(dets):
                dist = math.hypot(d[0] - px, d[1] - py)
                if dist <= gate:
                    pairs.append((dist, ti, di))
        pairs.sort()
        used_t: set[int] = set()
        used_d: set[int] = set()
        for dist, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._update_matched(tracks[ti], dets[di], dist, frame_idx)

        for ti, t in enumerate(tracks):
            if ti not in used_t:                         # ciemna faza: dryf = ruch własny + kamera
                t.x += t.dx + ego_dx
                t.y += t.dy + ego_dy
                t.dx *= 0.85
                t.dy *= 0.85
                t.miss += 1

        for di, d in enumerate(dets):
            if di not in used_d and len(self._tracks) < self.cfg.max_tracks:
                t = _TrackState(self._next_id, c, d, frame_idx, self.window, self._gx, self._gy)
                self._next_id += 1
                self._tracks[t.tid] = t
                tracks.append(t)

        halo, core = self._halo[c], self._core
        W, H = self.roi_w, self.roi_h
        for t in tracks:
            hw = max(3, int(0.75 * t.w + 1))
            hh = max(3, int(0.75 * t.h + 1))
            xi, yi = int(t.x), int(t.y)
            x0, x1 = max(0, xi - hw), min(W, xi + hw + 1)
            y0, y1 = max(0, yi - hh), min(H, yi + hh + 1)
            if x1 > x0 and y1 > y0:
                area = (x1 - x0) * (y1 - y0)
                val = (cv2.countNonZero(halo[y0:y1, x0:x1]) + cv2.countNonZero(core[y0:y1, x0:x1])) / area
            else:
                val = 0.0
                t.miss = self.max_miss + 1
            t.ring[t.head] = val
            t.head = (t.head + 1) % self.window
            t.count += 1
            t.age += 1

    def _update_matched(self, t: _TrackState, d: tuple, dist: float, frame_idx: int) -> None:
        x, y, w, h, sat, has_core, bg, val = d
        sx, sy = x - self._gx, y - self._gy              # pozycja w układzie stabilizowanym
        gap = max(1, frame_idx - t.last_obs_frame)
        vx, vy = (sx - t.last_sx) / gap, (sy - t.last_sy) / gap   # prędkość WŁASNA (bez ego-motion)
        if t.hits == 1:
            t.dx, t.dy = vx, vy
        else:
            t.dx = 0.5 * t.dx + 0.5 * vx
            t.dy = 0.5 * t.dy + 0.5 * vy
        t.resid_ema = 0.7 * t.resid_ema + 0.3 * dist
        t.x, t.y = x, y
        t.w = 0.7 * t.w + 0.3 * w
        t.h = 0.7 * t.h + 0.3 * h
        t.sat_ema = 0.7 * t.sat_ema + 0.3 * sat
        t.bg_ema = 0.7 * t.bg_ema + 0.3 * bg
        t.val_ema = 0.7 * t.val_ema + 0.3 * val
        t.last_sx, t.last_sy, t.last_obs_frame = sx, sy, frame_idx
        t.hits += 1
        t.core_hits += int(has_core)
        t.miss = 0

    # ------------------------------------------------------------------ #
    #  Frequency & Flicker Analyzer
    # ------------------------------------------------------------------ #
    def _ordered_series(self, t: _TrackState) -> np.ndarray:
        N = self.window
        n = min(t.count, N)
        start = (t.head - n) % N
        if start + n <= N:
            return t.ring[start:start + n].copy()
        out = np.empty(n, np.float32)
        first = N - start
        out[:first] = t.ring[start:]
        out[first:] = t.ring[: n - first]
        return out

    def _fft_tables(self, n: int) -> tuple:
        tab = self._fft_cache.get(n)
        if tab is None:
            nfft = max(64, 1 << (2 * n - 1).bit_length())         # zero-padding → dokładniejszy pik
            freqs = np.fft.rfftfreq(nfft, 1.0 / self.fps)
            lo, hi = self.cfg.fft_band_hz
            band = np.nonzero((freqs >= lo) & (freqs <= hi))[0]
            hw = max(1, int(round(1.5 * nfft / n)))               # ±1.5 binu oryginalnej rozdzielczości
            tab = (np.hanning(n).astype(np.float32), nfft, freqs, band, hw)
            self._fft_cache[n] = tab
        return tab

    def _spectrum(self, s: np.ndarray) -> tuple[float, float, float]:
        """(fft_hz, spectral_purity 0..1, snr) — Hann + rfft, bez składowej stałej."""
        win, nfft, freqs, band, hw = self._fft_tables(s.shape[0])
        x = (s - s.mean()) * win
        spec = np.abs(np.fft.rfft(x, nfft)) ** 2
        spec[0] = 0.0
        total = float(spec.sum())
        if total <= 1e-12 or band.size == 0:
            return 0.0, 0.0, 0.0
        fft_hz = float(freqs[int(np.argmax(spec))])
        kb = int(band[int(np.argmax(spec[band]))])
        e_peak = float(spec[max(1, kb - hw):kb + hw + 1].sum())
        rest = max(total - e_peak, 1e-12)
        return fft_hz, e_peak / total, e_peak / rest

    def _bursts(self, rising: list[int]) -> tuple[bool, float]:
        """Wielobłysk: impulsy zgrupowane w paczki, paczki powtarzalne → (True, Hz obwiedni)."""
        if len(rising) < 3:
            return False, 0.0
        starts, sizes = [rising[0]], [1]
        for a, b in zip(rising, rising[1:]):
            if b - a <= self.burst_gap:
                sizes[-1] += 1
            else:
                starts.append(b)
                sizes.append(1)
        if len(starts) < 2 or max(sizes) < 2 or starts[-1] == starts[0]:
            return False, 0.0
        return True, (len(starts) - 1) * self.fps / (starts[-1] - starts[0])

    def _analyze(self, t: _TrackState) -> None:
        cfg = self.cfg
        s = self._ordered_series(t)
        t.series = s
        n = s.shape[0]
        if n < 4:
            t.hz = t.hz_edges = t.fft_hz = t.purity = t.snr = t.crest = t.duty = t.lit = t.rng = 0.0
            t.multi_flash = False
            t.base_prob = 0.0
            return
        lo, hi = float(s.min()), float(s.max())
        mean = float(s.mean())
        t.lit = float(s[-1]) / hi if hi > 1e-6 else 0.0
        t.crest = hi / (mean + 1e-6)
        rng = hi - lo
        t.rng = rng
        rising: list[int] = []
        if rng < 0.05:
            t.hz_edges = 0.0
            t.duty = 1.0 if mean > 0.05 else 0.0
        else:
            th_hi, th_lo, th_mid = lo + 0.6 * rng, lo + 0.3 * rng, lo + 0.45 * rng
            vals = s.tolist()
            state = vals[0] >= th_mid
            trans, on = [], 0
            for i, v in enumerate(vals):
                if not state and v >= th_hi:
                    state = True
                    trans.append(i)
                    rising.append(i)
                elif state and v <= th_lo:
                    state = False
                    trans.append(i)
                on += v > th_mid
            t.duty = on / n
            t.hz_edges = ((len(trans) - 1) * self.fps / (2.0 * (trans[-1] - trans[0]))
                          if len(trans) >= 2 and trans[-1] > trans[0] else 0.0)

        if n >= cfg.fft_min_samples and rng >= 0.05:
            t.fft_hz, t.purity, t.snr = self._spectrum(s)
        else:
            t.fft_hz = t.purity = t.snr = 0.0

        mf, env_hz = self._bursts(rising) if t.crest > cfg.multiflash_crest else (False, 0.0)
        t.multi_flash = mf and cfg.multiflash_env_hz[0] <= env_hz <= cfg.multiflash_env_hz[1]

        if t.multi_flash:
            t.hz = env_hz                                 # obwiednia paczek double/triple flash
        elif t.purity >= cfg.purity_strobe and t.fft_hz > 0.0:
            t.hz = t.fft_hz                               # czyste widmo → FFT dokładniejsze
        else:
            t.hz = t.hz_edges

        freq_s = 1.0 if t.multi_flash else _freq_score(t.hz, t.color)
        if t.multi_flash:
            purity_f = 1.0                                # energia rozlana w harmoniczne — nie karzemy
        elif n >= cfg.fft_min_samples:
            purity_f = min(1.0, max(0.15, (t.purity - cfg.purity_floor) / cfg.purity_span))
        else:
            purity_f = 0.6                                # rozgrzewka okna — ostrożnie

        size = max(t.w, t.h, 1.0)
        t.motion = math.exp(-t.resid_ema / max(4.0, 0.5 * size)) if t.hits >= 2 else 0.3
        crest_s = min(1.0, max(0.0, (t.crest - 1.2) / 1.3))
        sat_s = min(1.0, max(0.0, (t.sat_ema - 110.0) / 110.0))
        core_ratio = t.core_hits / max(1, t.hits)
        quality = 0.35 * crest_s + 0.30 * sat_s + 0.20 * t.motion + 0.15 * core_ratio
        maturity = min(1.0, t.age / (0.5 * self.window)) * (1.0 if t.hits >= 2 else 0.35)
        # izolacja poświaty: duży obszar tego samego koloru wokół (niebo, dach) → kara
        iso_f = min(1.0, max(0.1, 1.0 - (t.bg_ema - cfg.iso_bg_ok) / cfg.iso_bg_span))
        # jasność poświaty: świecąca lampa vs odblask słońca na lakierze / niebie
        v_lo, v_hi = cfg.halo_v_blue if t.color == BLUE else cfg.halo_v_warm
        val_f = min(1.0, max(0.15, (t.val_ema - v_lo) / (v_hi - v_lo)))
        lo_px, hi_px = cfg.small_blob_px
        size_f = min(1.0, max(0.3, (size - lo_px) / (hi_px - lo_px)))
        p = maturity * freq_s * purity_f * iso_f * val_f * size_f * (0.35 + 0.65 * quality)
        if t.duty > 0.9:
            p *= 0.3
        if t.miss > self.miss_grace:
            p *= max(0.0, 1.0 - (t.miss - self.miss_grace) / (self.max_miss - self.miss_grace + 1))
        t.base_prob = min(1.0, p)

    # ------------------------------------------------------------------ #
    #  Relacje: odbicia, belka dachowa, wig-wag
    # ------------------------------------------------------------------ #
    def _similar_flicker(self, a: _TrackState, b: _TrackState) -> bool:
        cfg = self.cfg
        if a.hz > 0.7 and b.hz > 0.7 and abs(a.hz - b.hz) <= max(cfg.refl_hz_tol, 0.2 * max(a.hz, b.hz)):
            return True
        return a.rng >= 0.05 and b.rng >= 0.05 and _pearson(a.series, b.series) >= cfg.refl_corr_min

    def _relations(self, live: list[_TrackState]) -> None:
        cfg = self.cfg
        for t in live:
            t.is_reflection, t.group, t.wigwag_r = False, -1, 0.0
        n = len(live)
        if n >= 2:
            H, W = self.proc_h, self.proc_w
            refl_dy, refl_dx = cfg.refl_min_dy_frac * H, cfg.refl_max_dx_frac * W
            row_dy, row_dx = cfg.pair_max_dy_frac * H, cfg.pair_max_dx_frac * W
            row_pairs = []
            for i in range(n):
                a = live[i]
                for j in range(i + 1, n):
                    b = live[j]
                    ddx, ddy = abs(a.x - b.x), abs(a.y - b.y)
                    size = max(a.w, a.h, b.w, b.h)
                    if ddy >= refl_dy and ddx <= max(refl_dx, 2.0 * size):
                        upper, lower = (a, b) if a.y < b.y else (b, a)
                        if not upper.is_reflection and self._similar_flicker(a, b):
                            lower.is_reflection = True            # odbicie w jezdni / masce
                    elif ddy < row_dy and ddx <= max(row_dx, 10.0 * size):
                        row_pairs.append((i, j))

            parent = list(range(n))

            def find(i: int) -> int:
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i, j in row_pairs:
                a, b = live[i], live[j]
                if a.is_reflection or b.is_reflection:
                    continue
                pulsing = a.rng >= 0.05 and b.rng >= 0.05 and a.hz > 0.7 and b.hz > 0.7
                # jeden sterownik → ta sama częstotliwość podstawowa (wig-wag = ta sama f, przeciwna faza)
                same_f = pulsing and abs(a.hz - b.hz) <= max(cfg.pair_hz_tol, cfg.pair_hz_rel * max(a.hz, b.hz))
                r = _pearson(a.series, b.series) if same_f else 0.0
                if r < 0.0:
                    a.wigwag_r = min(a.wigwag_r, r)
                    b.wigwag_r = min(b.wigwag_r, r)
                tol = max(cfg.pair_vel_tol_px, 0.5 * max(math.hypot(a.dx, a.dy), math.hypot(b.dx, b.dy)))
                same_motion = math.hypot(a.dx - b.dx, a.dy - b.dy) <= tol
                same_rhythm = same_f and abs(r) >= cfg.pair_min_abs_corr
                if same_motion and same_rhythm:
                    parent[find(i)] = find(j)                 # wspólna belka

            comps: dict[int, list[int]] = {}
            for i in range(n):
                comps.setdefault(find(i), []).append(i)
            for members in comps.values():
                if len(members) >= 2:
                    gid = min(live[i].tid for i in members)
                    for i in members:
                        live[i].group = gid

        for t in live:
            p = t.base_prob
            if t.group >= 0:
                p += (1.0 - p) * cfg.lightbar_bonus * p
            if t.wigwag_r < cfg.wigwag_r:
                strength = min(1.0, (cfg.wigwag_r - t.wigwag_r) / 0.4)
                p += (1.0 - p) * cfg.wigwag_bonus * strength * max(t.base_prob, 0.3)
            t.prob = min(1.0, p)

    # ------------------------------------------------------------------ #
    def _score_and_aggregate(self) -> float:
        live, dead = [], []
        for tid, t in self._tracks.items():
            if t.miss > self.max_miss:
                dead.append(tid)
            else:
                self._analyze(t)
                live.append(t)
        for tid in dead:
            del self._tracks[tid]
        self._relations(live)

        grid = self.spatial_prob_grid
        dark = self.cfg.dark_frame_factor
        inv_w, inv_h = 1.0 / self.proc_w, 1.0 / self.proc_h
        # Agregacja PO GRUPACH (belka = jeden pojazd): lampy jednej grupy wzmacniają się nawzajem,
        # a niezależne, przypadkowe migotania (drzewa, odblaski) NIE sumują się w pewność klatki.
        groups: dict[int, list[tuple[_TrackState, float]]] = {}
        for t in live:
            if t.is_reflection:
                continue                                       # odbicie: zero wkładu
            p = t.prob * (dark + (1.0 - dark) * t.lit)          # szczyt błysku > ciemna przerwa
            groups.setdefault(t.group if t.group >= 0 else -t.tid, []).append((t, p))
            if p > 0.02:
                r = min(GRID_ROWS - 1, max(0, int((t.y + self.y_off) * inv_h * GRID_ROWS)))
                c = min(GRID_COLS - 1, max(0, int(t.x * inv_w * GRID_COLS)))
                if p > grid[r, c]:
                    grid[r, c] = p
                half = 0.5 * p
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= rr < GRID_ROWS and 0 <= cc < GRID_COLS and half > grid[rr, cc]:
                        grid[rr, cc] = half

        p_em = p_amber = 0.0
        for members in groups.values():
            em = sorted((p for t, p in members if t.color != AMBER), reverse=True)[:3]
            q = 1.0
            for p in em:
                q *= 1.0 - p
            g_em = 1.0 - q
            colors = {t.color for t, p in members if p > 0.3}
            if BLUE in colors and RED in colors:               # niebiesko-czerwona belka
                g_em = 1.0 - (1.0 - g_em) * 0.7
            p_em = max(p_em, g_em)
            p_amber = max([p_amber] + [p for t, p in members if t.color == AMBER])
        self.p_emergency, self.p_amber = p_em, p_amber
        return 1.0 - (1.0 - p_em) * (1.0 - self.cfg.amber_weight * p_amber)

    # ------------------------------------------------------------------ #
    def snapshot_tracks(self, min_prob: float = 0.05) -> tuple[LightTrack, ...]:
        iw, ih = 1.0 / self.proc_w, 1.0 / self.proc_h
        out = []
        for t in self._tracks.values():
            if t.prob < min_prob:
                continue
            name = COLOR_NAMES[t.color]
            out.append(LightTrack(
                track_id=t.tid, color=name, category=COLOR_CATEGORY[name],
                cx_norm=t.x * iw, cy_norm=(t.y + self.y_off) * ih, w_norm=t.w * iw, h_norm=t.h * ih,
                dx=t.dx, dy=t.dy, hz=t.hz, fft_hz=t.fft_hz,
                spectral_purity=t.purity, spectral_snr=t.snr, is_multi_flash=t.multi_flash,
                crest_factor=t.crest, halo_saturation=t.sat_ema, halo_value=t.val_ema,
                halo_isolation=max(0.0, 1.0 - t.bg_ema), duty_cycle=t.duty,
                motion_coherence=t.motion,
                is_paired_lightbar=t.group >= 0, lightbar_group_id=t.group,
                wigwag_corr=t.wigwag_r, is_reflection=t.is_reflection,
                track_prob=t.prob, age_frames=t.age, hits=t.hits, missed_frames=t.miss,
            ))
        out.sort(key=lambda lt: lt.track_prob, reverse=True)
        return tuple(out)


# =========================================================================== #
#  Etap 3 — zdarzenia i ROI dla zewnętrznego modelu
# =========================================================================== #
class EventAggregator:
    __slots__ = ("threshold", "gap_frames", "event_id", "_last_hit")

    def __init__(self, threshold: float, gap_frames: int) -> None:
        self.threshold = threshold
        self.gap_frames = gap_frames
        self.event_id = 0
        self._last_hit = -1

    def update(self, frame_idx: int, prob: float) -> int:
        if prob >= self.threshold:
            if self._last_hit < 0 or frame_idx - self._last_hit > self.gap_frames:
                self.event_id += 1
            self._last_hit = frame_idx
            return self.event_id
        if self._last_hit >= 0 and frame_idx - self._last_hit <= self.gap_frames:
            return self.event_id
        return -1


def compute_ai_roi(tracks: tuple[LightTrack, ...], native_w: int, native_h: int,
                   min_side: int = 640, min_track_prob: float = 0.3
                   ) -> tuple[tuple[float, float, float, float], tuple[int, int, int, int]]:
    """
    Kwadrat 1:1 w natywnych pikselach, bok ≥ min_side (lub min(W, H)). Rozszerzany mocniej
    w DÓŁ (sylwetka auta pod belką). Odbicia są pomijane, żeby ROI nie uciekał w asfalt.
    """
    src = [t for t in tracks if not t.is_reflection]
    sel = src[:1]
    if src:                       # skupisko wokół najsilniejszego światła (tracks są posortowane)
        ax, ay, rad = src[0].cx_norm * native_w, src[0].cy_norm * native_h, 0.45 * min_side
        sel += [t for t in src[1:] if t.track_prob >= min_track_prob
                and abs(t.cx_norm * native_w - ax) <= rad and abs(t.cy_norm * native_h - ay) <= rad]
    if sel:
        x1 = min(t.cx_norm - 0.5 * t.w_norm for t in sel) * native_w
        x2 = max(t.cx_norm + 0.5 * t.w_norm for t in sel) * native_w
        y1 = min(t.cy_norm - 0.5 * t.h_norm for t in sel) * native_h
        y2 = max(t.cy_norm + 0.5 * t.h_norm for t in sel) * native_h
    else:
        x1 = x2 = 0.5 * native_w
        y1 = y2 = 0.45 * native_h
    bw, bh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
    s = max(bw, bh)

    pad_x = 0.25 * bw + 1.5 * s
    pad_up = 0.5 * bh + 0.01 * native_h
    pad_down = max(1.2 * bw, 4.0 * s) + 0.03 * native_h
    ex1, ex2 = x1 - pad_x, x2 + pad_x
    ey1, ey2 = y1 - pad_up, y2 + pad_down

    side = max(ex2 - ex1, ey2 - ey1, float(min_side))
    side = min(side, float(native_w), float(native_h))
    side_i = int(side)

    cx, cy = 0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2)
    sx1 = cx - 0.5 * side
    sy1 = min(cy - 0.5 * side, y1 - 0.5 * bh)
    sx1 = int(round(min(max(sx1, 0.0), native_w - side_i)))
    sy1 = int(round(min(max(sy1, 0.0), native_h - side_i)))
    px = (sx1, sy1, sx1 + side_i, sy1 + side_i)
    norm = (px[0] / native_w, px[1] / native_h, px[2] / native_w, px[3] / native_h)
    return norm, px


# =========================================================================== #
#  Spięcie kaskady (jedna klatka)
# =========================================================================== #
class PreAIPipeline:
    def __init__(self, native_w: int, native_h: int, fps: float, cfg: PreAIConfig,
                 stats: PipelineStats) -> None:
        self.cfg, self.stats = cfg, stats
        self.native_w, self.native_h, self.fps = native_w, native_h, fps
        self.scaled = native_w > cfg.max_native_width_no_scale
        if self.scaled:
            self.proc_w = cfg.proc_width
            self.proc_h = int(native_h * (cfg.proc_width / native_w))
            self.proc_h -= self.proc_h & 1
        else:
            self.proc_w, self.proc_h = native_w, native_h
        self.y0 = int(round(cfg.roi_y0 * self.proc_h))
        self.y1 = int(round(cfg.roi_y1 * self.proc_h))
        roi_h, roi_w = self.y1 - self.y0, self.proc_w

        hist_off = max(1, int(round(cfg.history_offset_base * fps / cfg.base_fps)))
        hold = max(1, int(round(cfg.hold_seconds * fps)))
        min_px = max(cfg.gate_min_px_abs, int(cfg.gate_min_px_frac * roi_h * roi_w))
        self.gate = FastPixelGate(roi_h, roi_w, hist_off, hold, cfg.gate_jump_thr, cfg.gate_v_min, min_px)
        self.scene = SceneAnalyzer(roi_h, roi_w, cfg)
        self.tracker = LightBlobTracker(roi_h, roi_w, self.y0, self.proc_w, self.proc_h, fps, cfg)
        self.events = EventAggregator(cfg.prob_threshold, max(1, int(round(cfg.event_gap_s * fps))))
        self._reformat_kw = {"width": self.proc_w, "height": self.proc_h, "format": "bgr24",
                             "interpolation": cfg.interpolation}

        stats.native_w, stats.native_h = native_w, native_h
        stats.proc_w, stats.proc_h = self.proc_w, self.proc_h
        stats.fps, stats.scaled = fps, self.scaled
        stats.history_offset, stats.hold_frames = hist_off, hold

    def _decode_proc(self, frame: av.VideoFrame) -> np.ndarray:
        if not self.scaled:
            return frame.to_ndarray(format="bgr24")
        try:
            return frame.reformat(**self._reformat_kw).to_ndarray()
        except (TypeError, ValueError):
            self._reformat_kw.pop("interpolation", None)
            return frame.reformat(**self._reformat_kw).to_ndarray()

    def process(self, frame: av.VideoFrame, frame_idx: int) -> CandidatePacket | None:
        st = self.stats
        pc = time.perf_counter
        t0 = pc()
        proc = self._decode_proc(frame)
        t1 = pc()
        st.convert_s += t1 - t0
        st.frames += 1

        # ---- Etap 1 ----
        roi = proc[self.y0:self.y1]
        active = self.gate.step(roi)
        scene = self.scene
        scene.observe(roi)
        st.light_mode_frames[scene.mode] += 1
        st.mean_luma_sum += scene.mean_luma
        t2 = pc()
        st.stage1_s += t2 - t1
        if not active:
            st.stage1_rejected += 1
            return None

        # ---- Etap 2 ----
        gdx, gdy = (scene.ego_shift()[:2] if self.cfg.ego_motion else (0.0, 0.0))
        st.ego_abs_sum += math.hypot(gdx, gdy)
        frame_prob = self.tracker.update(roi, frame_idx, gdx, gdy, scene.mode)
        t3 = pc()
        st.stage2_s += t3 - t2
        st.stage2_frames += 1

        # ---- Etap 3 ----
        event_id = self.events.update(frame_idx, frame_prob)
        if frame_prob < self.cfg.prob_threshold:
            st.stage3_s += pc() - t3
            return None
        native = proc if not self.scaled else frame.to_ndarray(format="bgr24")
        tracks = self.tracker.snapshot_tracks()
        roi_norm, roi_px = compute_ai_roi(tracks, self.native_w, self.native_h,
                                          self.cfg.ai_crop_min_side_px, self.cfg.roi_track_min_prob)
        pts = frame.time if frame.time is not None else frame_idx / self.fps
        pkt = CandidatePacket(
            frame_idx=frame_idx, pts_sec=float(pts), frame_bgr=native,
            frame_probability=frame_prob,
            emergency_score=self.tracker.p_emergency, amber_score=self.tracker.p_amber,
            active_event_id=event_id, recommended_roi_norm=roi_norm, roi_px=roi_px,
            tracks=tracks, spatial_prob_grid=self.tracker.spatial_prob_grid.copy(),
            mean_luma=scene.mean_luma, light_mode=scene.mode, ego_dx=gdx, ego_dy=gdy,
            stage1_ms=(t2 - t1) * 1e3, stage2_ms=(t3 - t2) * 1e3,
        )
        st.packets += 1
        st.events = self.events.event_id
        st.stage3_s += pc() - t3
        return pkt


# =========================================================================== #
#  Wątek producenta
# =========================================================================== #
def pre_ai_worker(video_path: str, out_buffer: RealtimePeakBuffer, stats: PipelineStats,
                  stop_event: threading.Event, cfg: PreAIConfig | None = None,
                  realtime: bool = False,
                  on_packet: Callable[[CandidatePacket], None] | None = None) -> None:
    """Dekoduje wideo i zasila RealtimePeakBuffer. Wyjątki trafiają do `stats.error`."""
    cfg = cfg or PreAIConfig()
    t_start = time.perf_counter()
    try:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            native_w = stream.width or stream.codec_context.width
            native_h = stream.height or stream.codec_context.height
            rate = stream.average_rate or stream.guessed_rate or cfg.base_fps
            fps = float(rate) if float(rate) > 0 else cfg.base_fps
            pipeline = PreAIPipeline(native_w, native_h, fps, cfg, stats)

            frames = container.decode(stream)
            idx = 0
            while not stop_event.is_set():
                td = time.perf_counter()
                frame = next(frames, None)
                stats.decode_s += time.perf_counter() - td
                if frame is None:
                    break
                if realtime and frame.time is not None:
                    lag = frame.time - (time.perf_counter() - t_start)
                    if lag > 0:
                        time.sleep(lag)
                pkt = pipeline.process(frame, idx)
                if pkt is not None:
                    if on_packet is not None:
                        on_packet(pkt)                     # hook w RAM (np. rejestr zdarzeń)
                    out_buffer.push(pkt)                   # nigdy nie blokuje
                idx += 1
    except Exception as exc:  # noqa: BLE001 — przekazujemy do sesji
        stats.error = f"{type(exc).__name__}: {exc}"
    finally:
        stats.wall_s = time.perf_counter() - t_start
        stats.finished = True
        out_buffer.close()


# =========================================================================== #
#  PUBLICZNE API — PreAISession
# =========================================================================== #
class PreAISession:
    """
    Uruchamia Pre-AI w wątku w tle i oddaje pakiety z RAM.

        with PreAISession("film.mp4") as session:
            for packet in session:
                ...

    * `get_next_packet(timeout)` → najlepszy świeży pakiet albo None (timeout / koniec);
      koniec strumienia sprawdzisz przez `session.finished`.
    * Iteracja kończy się, gdy wideo się skończy i bufor jest pusty; błąd producenta
      jest wtedy rzucany jako RuntimeError.
    * `on_packet` — opcjonalny callback wołany w wątku producenta dla KAŻDEGO pakietu
      (również tych, które konsument pominie); musi być szybki.
    """

    def __init__(self, source: str, config: PreAIConfig | None = None, *, buffer_size: int = 3,
                 realtime: bool = False,
                 on_packet: Callable[[CandidatePacket], None] | None = None) -> None:
        self.source = source
        self.config = config or PreAIConfig()
        self.realtime = realtime
        self.stats = PipelineStats()
        self._buffer = RealtimePeakBuffer(buffer_size)
        self._stop = threading.Event()
        self._on_packet = on_packet
        self._thread: threading.Thread | None = None

    # -- cykl życia ------------------------------------------------------------ #
    def start(self) -> "PreAISession":
        if self._thread is None:
            self._thread = threading.Thread(
                target=pre_ai_worker, name="pre-ai-producer", daemon=True,
                args=(self.source, self._buffer, self.stats, self._stop, self.config,
                      self.realtime, self._on_packet))
            self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._buffer.close()

    def __enter__(self) -> "PreAISession":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- odbiór pakietów -------------------------------------------------------- #
    def get_next_packet(self, timeout: float | None = 0.5) -> CandidatePacket | None:
        if self._thread is None:
            raise RuntimeError("PreAISession nie jest uruchomiona (użyj `with` albo start())")
        return self._buffer.pop_best_latest(timeout)

    @property
    def finished(self) -> bool:
        """True, gdy producent skończył i w buforze nie ma już pakietów."""
        return self._buffer.is_drained()

    def __iter__(self) -> Iterator[CandidatePacket]:
        while True:
            pkt = self.get_next_packet(0.25)
            if pkt is not None:
                yield pkt
            elif self.finished:
                break
        if self.stats.error:
            raise RuntimeError(f"Pre-AI producer failed: {self.stats.error}")

    @property
    def buffer_stats(self) -> dict[str, int]:
        b = self._buffer
        return {"pushed": b.pushed, "overwritten": b.overwritten,
                "discarded": b.discarded, "popped": b.popped}
