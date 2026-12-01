"""Relacje między torami: odbicia (mokry asfalt / maska), belka dachowa, wig-wag.

* odbicie: niżej, ta sama kolumna X, ten sam rytm → zero wkładu do wyniku i do ROI,
* belka: ta sama wysokość, zgodny ruch, ta sama częstotliwość i skorelowana jasność (wspólny sterownik),
* wig-wag: jak belka, ale korelacja ujemna (gasną i zapalają się na zmianę) → silny bonus.
"""
from __future__ import annotations

import math

from .flicker_analysis import pearson
from .pre_ai_config import PreAIConfig
from .track_state import TrackState


def apply_relations(live: list[TrackState], cfg: PreAIConfig, frame_w: int, frame_h: int) -> None:
    """Ustawia is_reflection, group, wigwag_r i końcowe prob każdego toru."""
    for t in live:
        t.is_reflection, t.group, t.wigwag_r = False, -1, 0.0
    if len(live) >= 2:
        row_pairs = _scan_pairs(live, cfg, frame_w, frame_h)
        parent = list(range(len(live)))
        for i, j in row_pairs:
            _link_row_pair(live[i], live[j], i, j, parent, cfg)
        _assign_groups(live, parent)
    for t in live:
        t.prob = _with_bonuses(t, cfg)


def _scan_pairs(live: list[TrackState], cfg: PreAIConfig, frame_w: int, frame_h: int) -> list[tuple[int, int]]:
    """Oznacza odbicia; zwraca pary leżące w jednym rzędzie (kandydaci na belkę / wig-wag)."""
    refl_dy, refl_dx = cfg.refl_min_dy_frac * frame_h, cfg.refl_max_dx_frac * frame_w
    row_dy, row_dx = cfg.pair_max_dy_frac * frame_h, cfg.pair_max_dx_frac * frame_w
    pairs = []
    for i, a in enumerate(live):
        for j in range(i + 1, len(live)):
            b = live[j]
            ddx, ddy, size = abs(a.x - b.x), abs(a.y - b.y), max(a.w, a.h, b.w, b.h)
            if ddy >= refl_dy and ddx <= max(refl_dx, cfg.refl_dx_size_mult * size):
                upper, lower = (a, b) if a.y < b.y else (b, a)
                if _is_reflection_of(lower, upper, cfg):
                    lower.is_reflection = True
            elif ddy < row_dy and ddx <= max(row_dx, cfg.pair_dx_size_mult * size):
                pairs.append((i, j))
    return pairs


def _is_reflection_of(lower: TrackState, upper: TrackState, cfg: PreAIConfig) -> bool:
    """Odbicie w jezdni: ten sam rytm i CIEMNIEJSZE od źródła (lampa w zderzaku świeci równie mocno)."""
    if upper.is_reflection or lower.val_ema >= cfg.refl_max_brightness_ratio * upper.val_ema:
        return False
    return _similar_flicker(lower, upper, cfg)


def _similar_flicker(a: TrackState, b: TrackState, cfg: PreAIConfig) -> bool:
    """Ten sam rytm: zbliżona częstotliwość albo silnie dodatnia korelacja jasności."""
    m = cfg.pulsing_min_hz
    if a.hz > m and b.hz > m and abs(a.hz - b.hz) <= max(cfg.refl_hz_tol, cfg.refl_hz_rel * max(a.hz, b.hz)):
        return True
    pulsing = a.rng >= cfg.signal_min_range and b.rng >= cfg.signal_min_range
    return pulsing and pearson(a.series, b.series, cfg.pearson_min_len) >= cfg.refl_corr_min


def _link_row_pair(a: TrackState, b: TrackState, i: int, j: int, parent: list[int], cfg: PreAIConfig) -> None:
    """Wig-wag (korelacja ujemna) i łączenie w belkę (zgodny ruch + rytm)."""
    if a.is_reflection or b.is_reflection:
        return
    pulsing = (a.rng >= cfg.signal_min_range and b.rng >= cfg.signal_min_range
               and a.hz > cfg.pulsing_min_hz and b.hz > cfg.pulsing_min_hz)
    same_f = pulsing and abs(a.hz - b.hz) <= max(cfg.pair_hz_tol, cfg.pair_hz_rel * max(a.hz, b.hz))
    r = pearson(a.series, b.series, cfg.pearson_min_len) if same_f else 0.0
    if r < 0.0:
        a.wigwag_r, b.wigwag_r = min(a.wigwag_r, r), min(b.wigwag_r, r)
    speed = max(math.hypot(a.dx, a.dy), math.hypot(b.dx, b.dy))
    same_motion = math.hypot(a.dx - b.dx, a.dy - b.dy) <= max(cfg.pair_vel_tol_px, cfg.pair_vel_rel * speed)
    clean = max(a.snr, b.snr) >= cfg.pair_min_snr          # oba z płaskim widmem → nie belka
    if same_motion and same_f and clean and abs(r) >= cfg.pair_min_abs_corr:
        parent[_find(parent, i)] = _find(parent, j)


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _assign_groups(live: list[TrackState], parent: list[int]) -> None:
    """Składowe z ≥ 2 torami dostają wspólne lightbar_group_id (najmniejsze tid)."""
    comps: dict[int, list[TrackState]] = {}
    for i, t in enumerate(live):
        comps.setdefault(_find(parent, i), []).append(t)
    for members in comps.values():
        if len(members) >= 2:
            gid = min(t.tid for t in members)
            for t in members:
                t.group = gid


def _with_bonuses(t: TrackState, cfg: PreAIConfig) -> float:
    """Bonus belki (proporcjonalny do pewności) i wig-wag (zależny od siły przeciwfazy)."""
    p = t.base_prob
    if t.group >= 0:
        p += (1.0 - p) * cfg.lightbar_bonus * t.base_prob
    if t.wigwag_r < cfg.wigwag_r:
        strength = min(1.0, (cfg.wigwag_r - t.wigwag_r) / cfg.wigwag_span)
        p += (1.0 - p) * cfg.wigwag_bonus * strength * max(t.base_prob, cfg.wigwag_min_base)
    return min(1.0, p)
