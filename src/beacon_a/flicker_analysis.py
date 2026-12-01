"""Frequency & Flicker Analyzer – czyste funkcje na buforze jasności toru.

* histereza → przejścia (↑/↓) → częstotliwość z półokresów,
* FFT (okno Hanna, bez składowej stałej, zero-padding) → fft_hz, czystość widmowa, SNR,
* paczki impulsów → wielobłysk LED (double/triple flash) i częstotliwość obwiedni,
* korelacja Pearsona dwóch torów (wig-wag, belka, odbicia),
* profil częstotliwości: stałe / kierunkowskaz / stroboskop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .pre_ai_config import COLOR_KEYS, PreAIConfig


@dataclass(slots=True)
class Transitions:
    """Wynik histerezy na serii jasności."""

    all: list[int]          # indeksy wszystkich przejść
    rising: list[int]       # tylko zapalenia
    duty: float             # ułamek próbek „włączonych”
    starts_on: bool = False  # [motion-verify] seria zaczyna się w fazie zapalonej (błysk sprzed okna)


def hysteresis(vals: list[float], lo: float, rng: float, cfg: PreAIConfig) -> Transitions:
    """Przejścia z histerezą; stan początkowy wynika z pierwszej próbki (to nie jest zbocze)."""
    th_hi, th_lo, th_mid = lo + cfg.edge_hi * rng, lo + cfg.edge_lo * rng, lo + cfg.edge_mid * rng
    state, trans, rising, on = vals[0] >= th_mid, [], [], 0
    for i, v in enumerate(vals):
        if not state and v >= th_hi:
            state = True
            trans.append(i)
            rising.append(i)
        elif state and v <= th_lo:
            state = False
            trans.append(i)
        on += v > th_mid
    return Transitions(trans, rising, on / len(vals), vals[0] >= th_mid)


def half_period_hz(trans: list[int], fps: float) -> float:
    """Częstotliwość z przejść (co pół okresu); jedno przejście = skok bez pulsacji → 0 Hz."""
    if len(trans) < 2 or trans[-1] <= trans[0]:
        return 0.0
    return (len(trans) - 1) * fps / (2.0 * (trans[-1] - trans[0]))


class FFTTables:
    """Okna Hanna, siatki częstotliwości i pasmo stroboskopu – liczone raz na długość serii."""

    def __init__(self, fps: float, cfg: PreAIConfig) -> None:
        self.fps, self.cfg = fps, cfg
        self._cache: dict[int, tuple] = {}

    def get(self, n: int) -> tuple:
        """(okno, nfft, częstotliwości, indeksy pasma, połowa szerokości piku w binach)."""
        tab = self._cache.get(n)
        if tab is None:
            cfg = self.cfg
            nfft = max(cfg.fft_min_nfft, 1 << (2 * n - 1).bit_length())   # zero-padding
            freqs = np.fft.rfftfreq(nfft, 1.0 / self.fps)
            lo, hi = cfg.fft_band_hz
            band = np.nonzero((freqs >= lo) & (freqs <= hi))[0]
            hw = max(1, int(round(cfg.fft_peak_halfwidth_bins * nfft / n)))
            tab = (np.hanning(n).astype(np.float32), nfft, freqs, band, hw)
            self._cache[n] = tab
        return tab


def spectrum(s: np.ndarray, tables: FFTTables) -> tuple[float, float, float]:
    """(fft_hz, spectral_purity 0..1, snr). Czystość = energia wokół piku w paśmie / całość."""
    win, nfft, freqs, band, hw = tables.get(s.shape[0])
    spec = np.abs(np.fft.rfft((s - s.mean()) * win, nfft)) ** 2
    spec[0] = 0.0
    total = float(spec.sum())
    if total <= 0.0 or band.size == 0:
        return 0.0, 0.0, 0.0
    fft_hz = float(freqs[int(np.argmax(spec))])
    kb = int(band[int(np.argmax(spec[band]))])
    e_peak = float(spec[max(1, kb - hw):kb + hw + 1].sum())
    rest, snr_max = total - e_peak, tables.cfg.snr_max     # limit: wartość skończona w JSON/CSV
    return fft_hz, e_peak / total, (min(snr_max, e_peak / rest) if rest > 0.0 else snr_max)


def bursts(rising: list[int], gap_frames: int, fps: float) -> tuple[bool, float]:
    """Wielobłysk: zapalenia zgrupowane w powtarzalne paczki → (True, Hz obwiedni)."""
    if len(rising) < 3:
        return False, 0.0
    starts, sizes = [rising[0]], [1]
    for a, b in zip(rising, rising[1:]):
        if b - a <= gap_frames:
            sizes[-1] += 1
        else:
            starts.append(b)
            sizes.append(1)
    if len(starts) < 2 or max(sizes) < 2 or starts[-1] == starts[0]:
        return False, 0.0
    return True, (len(starts) - 1) * fps / (starts[-1] - starts[0])


def pearson(a: np.ndarray, b: np.ndarray, min_len: int) -> float:
    """Korelacja ostatnich wspólnych próbek dwóch torów (0, gdy za krótko lub płasko)."""
    m = min(a.shape[0], b.shape[0])
    if m < min_len:
        return 0.0
    x, y = a[-m:] - a[-m:].mean(), b[-m:] - b[-m:].mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.dot(x, y)) / den if den > 0.0 else 0.0


def freq_score(hz: float, color: int, cfg: PreAIConfig) -> float:
    """Profil częstotliwości: stałe (~0 Hz) i kierunkowskazy karane, stroboskop 2–12 Hz premiowany."""
    if hz < cfg.freq_steady_hz:
        return 0.0                                            # słońce, odblask, STOP
    turn_lo, turn_hi = cfg.freq_turn_band_hz
    if hz < turn_lo:
        return cfg.freq_slow_score
    if hz <= turn_hi:
        return cfg.freq_turn_score[COLOR_KEYS[color]]
    if hz < cfg.freq_strobe_min_hz:
        return cfg.freq_near_strobe_score
    return 1.0 if hz <= cfg.freq_strobe_max_hz else cfg.freq_alias_score
