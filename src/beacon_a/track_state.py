"""Stan jednego toru światła + jego analiza sygnału i ocena (track_prob bez relacji)."""
from __future__ import annotations

import math

import numpy as np

from .blobs import Detection
from .flicker_analysis import FFTTables, bursts, freq_score, half_period_hz, hysteresis, spectrum
from .pre_ai_config import BLUE, RED, PreAIConfig


class TrackState:
    """Pozycja (pas roboczy), prędkość WŁASNA (bez ruchu kamery), bufor jasności i cechy."""

    __slots__ = ("tid", "color", "x", "y", "w", "h", "dx", "dy", "last_sx", "last_sy", "last_obs_frame",
                 "ring", "head", "count", "age", "hits", "miss", "resid_ema", "sat_ema", "val_ema",
                 "bg_ema", "core_hits", "series", "rng", "lit", "hz", "hz_edges", "fft_hz", "purity",
                 "snr", "multi_flash", "crest", "duty", "motion", "base_prob", "prob", "group",
                 "wigwag_r", "is_reflection")

    def __init__(self, tid: int, color: int, d: Detection, frame_idx: int, window: int,
                 gx: float, gy: float) -> None:
        self.tid, self.color = tid, color
        self.x, self.y, self.w, self.h = d.x, d.y, float(d.w), float(d.h)
        self.dx = self.dy = 0.0
        self.last_sx, self.last_sy, self.last_obs_frame = d.x - gx, d.y - gy, frame_idx
        self.ring = np.zeros(window, np.float32)
        self.head = self.count = self.age = self.miss = 0
        self.hits, self.core_hits = 1, int(d.has_core)
        self.resid_ema, self.sat_ema, self.val_ema, self.bg_ema = 0.0, d.sat, d.val, d.bg
        self.series = self.ring[:0]
        self.rng = self.lit = self.hz = self.hz_edges = self.fft_hz = 0.0
        self.purity = self.snr = self.crest = self.duty = self.motion = 0.0
        self.base_prob = self.prob = self.wigwag_r = 0.0
        self.multi_flash = self.is_reflection = False
        self.group = -1

    def push_sample(self, value: float) -> None:
        """Dopisuje próbkę jasności do bufora pierścieniowego."""
        self.ring[self.head] = value
        self.head = (self.head + 1) % self.ring.shape[0]
        self.count += 1
        self.age += 1

    def ordered_series(self) -> np.ndarray:
        """Bufor jasności w kolejności czasowej (kopia)."""
        n_max = self.ring.shape[0]
        n = min(self.count, n_max)
        start = (self.head - n) % n_max
        if start + n <= n_max:
            return self.ring[start:start + n].copy()
        return np.concatenate((self.ring[start:], self.ring[: n - (n_max - start)]))


class TrackScorer:
    """Liczy cechy migotania i base_prob toru (bez relacji z innymi torami)."""

    def __init__(self, fps: float, window: int, max_miss: int, miss_grace: int, cfg: PreAIConfig) -> None:
        self.fps, self.window, self.max_miss, self.miss_grace, self.cfg = fps, window, max_miss, miss_grace, cfg
        self.fft = FFTTables(fps, cfg)
        self.burst_gap = max(cfg.burst_gap_min_frames, int(round(cfg.burst_gap_s * fps)))

    def fft_reliable(self, n: int) -> bool:
        """Rozdzielczość FFT (fps/n) wystarcza, by odróżnić kierunkowskaz od stroboskopu."""
        return self.fps / n <= self.cfg.fft_max_resolution_hz

    def analyze(self, t: TrackState) -> None:
        """Pełna analiza toru: sygnał → widmo → częstotliwość → base_prob."""
        t.series = s = t.ordered_series()
        if s.shape[0] < self.cfg.min_series_len:
            t.hz = t.hz_edges = t.fft_hz = t.purity = t.snr = t.crest = t.duty = t.lit = t.rng = 0.0
            t.multi_flash, t.base_prob = False, 0.0
            return
        rising = self._signal(t, s)
        self._spectral(t, s, rising)
        t.base_prob = self._score(t, s.shape[0])

    def _signal(self, t: TrackState, s: np.ndarray) -> list[int]:
        """Jasność bieżąca, crest factor, duty cycle i częstotliwość z półokresów."""
        lo, hi, mean = float(s.min()), float(s.max()), float(s.mean())
        t.lit = float(s[-1]) / hi if hi > 0.0 else 0.0
        t.crest = hi / mean if mean > 0.0 else 0.0
        t.rng = hi - lo
        if t.rng < self.cfg.signal_min_range:
            t.hz_edges, t.duty = 0.0, (1.0 if mean > self.cfg.signal_min_range else 0.0)
            return []
        tr = hysteresis(s.tolist(), lo, t.rng, self.cfg)
        t.duty, t.hz_edges = tr.duty, half_period_hz(tr.all, self.fps)
        return tr.rising

    def _spectral(self, t: TrackState, s: np.ndarray, rising: list[int]) -> None:
        """FFT + wielobłysk, potem wybór częstotliwości używanej do oceny."""
        cfg = self.cfg
        if self.fft_reliable(s.shape[0]) and t.rng >= cfg.signal_min_range:
            t.fft_hz, t.purity, t.snr = spectrum(s, self.fft)
        else:
            t.fft_hz = t.purity = t.snr = 0.0
        mf, env_hz = bursts(rising, self.burst_gap, self.fps) if t.crest > cfg.multiflash_crest else (False, 0.0)
        t.multi_flash = mf and cfg.multiflash_env_hz[0] <= env_hz <= cfg.multiflash_env_hz[1]
        if t.multi_flash:
            t.hz = env_hz                                 # obwiednia paczek błysków
        elif t.purity >= cfg.purity_strobe and t.fft_hz > 0.0:
            t.hz = t.fft_hz                               # czyste widmo → FFT dokładniejsze
        else:
            t.hz = t.hz_edges

    def _score(self, t: TrackState, n: int) -> float:
        """base_prob = dojrzałość × rytm × czystość × wygląd × jakość, z karami."""
        cfg = self.cfg
        freq_s = 1.0 if t.multi_flash else freq_score(t.hz, t.color, cfg)
        maturity = min(1.0, t.age / (cfg.maturity_window_frac * self.window))
        maturity *= 1.0 if t.hits >= 2 else cfg.maturity_single_hit
        p = maturity * freq_s * self._purity_factor(t, n) * self._appearance_factor(t)
        p *= cfg.quality_base + (1.0 - cfg.quality_base) * self._quality(t)
        if t.duty > cfg.steady_duty:
            p *= cfg.steady_penalty                      # świeci prawie cały czas
        if self._red_paint_like(t):
            p *= cfg.red_lowsnr_penalty                  # lakier / odblask, nie lampa
        if t.miss > self.miss_grace:                     # zgaszony dłużej niż przerwa stroboskopu
            p *= max(0.0, 1.0 - (t.miss - self.miss_grace) / (self.max_miss - self.miss_grace + 1))
        return min(1.0, p)

    def _red_paint_like(self, t: TrackState) -> bool:
        """Czerwona plama bez prześwietlonego rdzenia i bez czystego rytmu (niski SNR)."""
        cfg = self.cfg
        core_ratio = t.core_hits / max(1, t.hits)
        return t.color == RED and t.snr < cfg.red_lowsnr_snr and core_ratio < cfg.red_core_min_ratio

    def _purity_factor(self, t: TrackState, n: int) -> float:
        """Płaskie widmo (np. słońce przez drzewa) karane; wielobłysk i rozgrzewka – osobno."""
        cfg = self.cfg
        if t.multi_flash:
            return 1.0
        if not self.fft_reliable(n):
            return cfg.purity_warmup_factor
        return _clip((t.purity - cfg.purity_floor) / cfg.purity_span, cfg.purity_min_factor)

    def _appearance_factor(self, t: TrackState) -> float:
        """Izolacja poświaty × jasność poświaty × wiarygodność rozmiaru."""
        cfg = self.cfg
        iso_f = _clip(1.0 - (t.bg_ema - cfg.iso_bg_ok) / cfg.iso_bg_span, cfg.iso_min_factor)
        v_lo, v_hi = cfg.halo_v_blue if t.color == BLUE else cfg.halo_v_warm
        val_f = _clip((t.val_ema - v_lo) / (v_hi - v_lo), cfg.halo_v_min_factor)
        lo_px, hi_px = cfg.small_blob_px
        size_f = _clip((max(t.w, t.h, 1.0) - lo_px) / (hi_px - lo_px), cfg.small_blob_min_factor)
        return iso_f * val_f * size_f

    def _quality(self, t: TrackState) -> float:
        """Ważona suma: crest factor, nasycenie poświaty, spójność ruchu, obecność rdzenia."""
        cfg, wq = self.cfg, self.cfg.quality_weights
        size = max(t.w, t.h, 1.0)
        scale = max(cfg.motion_min_scale_px, cfg.motion_size_mult * size)
        t.motion = math.exp(-t.resid_ema / scale) if t.hits >= 2 else cfg.motion_prior
        crest_s = _clip((t.crest - cfg.crest_norm[0]) / (cfg.crest_norm[1] - cfg.crest_norm[0]), 0.0)
        sat_s = _clip((t.sat_ema - cfg.saturation_norm[0]) / (cfg.saturation_norm[1] - cfg.saturation_norm[0]), 0.0)
        core_ratio = t.core_hits / max(1, t.hits)
        return (wq["crest"] * crest_s + wq["saturation"] * sat_s
                + wq["motion"] * t.motion + wq["core"] * core_ratio)


def _clip(v: float, lo: float) -> float:
    return min(1.0, max(lo, v))
