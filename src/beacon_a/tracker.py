"""Etap 2 – LightBlobTracker: plamy → tory w czasie → ocena → frame_probability i mapa 9x16.

Ruch kamery (ego-motion) jest dodawany do predykcji i odejmowany od prędkości toru, więc
podskoki auta i zakręty nie robią sztucznego ruchu statycznych latarni i znaków.
"""
from __future__ import annotations

import math

import numpy as np

from .blobs import BlobDetector, Detection
from .contracts import COLOR_CATEGORY, COLOR_NAMES, GRID_COLS, GRID_ROWS, LightTrack
from .pre_ai_config import AMBER, BLUE, COLOR_KEYS, COLORS, DUSK, RED, PreAIConfig
from .relations import apply_relations
from .track_state import TrackScorer, TrackState


class LightBlobTracker:
    """Śledzi plamy Core+Halo i zwraca pewność klatki (0..1)."""

    def __init__(self, roi_h: int, roi_w: int, roi_y_offset: int, proc_w: int, proc_h: int,
                 fps: float, cfg: PreAIConfig) -> None:
        self.cfg, self.fps, self.y_off, self.proc_w, self.proc_h = cfg, fps, roi_y_offset, proc_w, proc_h
        self.window = max(cfg.track_window_min_frames, int(round(cfg.track_window_s * fps)))
        self.max_miss = max(2, int(round(cfg.track_max_miss_s * fps)))
        miss_grace = min(self.max_miss - 1, max(1, int(round(cfg.track_miss_grace_s * fps))))
        self.blobs = BlobDetector(roi_h, roi_w, cfg)
        self.scorer = TrackScorer(fps, self.window, self.max_miss, miss_grace, cfg)
        self.spatial_prob_grid = np.zeros((GRID_ROWS, GRID_COLS), np.float32)
        self._tracks: dict[int, TrackState] = {}
        self._next_id, self._last_frame = 1, -1
        self._gx = self._gy = 0.0                    # skumulowany ruch kamery (układ stabilizowany)
        self.p_emergency = self.p_amber = 0.0

    def update(self, roi_bgr: np.ndarray, frame_idx: int, ego_dx: float = 0.0, ego_dy: float = 0.0,
               light_mode: str = DUSK, white_mask: np.ndarray | None = None) -> float:
        """Przetwarza klatkę pasa roboczego, zwraca frame_probability."""
        self._advance(frame_idx, ego_dx, ego_dy)
        self.blobs.prepare(roi_bgr, light_mode, white_mask)   # [white-flash]
        for c in COLORS:
            self._associate(c, self.blobs.detect(c), frame_idx, ego_dx, ego_dy)
        self.scorer.hold_active = light_mode in self.cfg.fh_modes    # [flash-hold]
        live = self._analyze_live()
        apply_relations(live, self.cfg, self.proc_w, self.proc_h)
        return self._aggregate(live)

    def _advance(self, frame_idx: int, ego_dx: float, ego_dy: float) -> None:
        """Po długiej przerwie (bramka zamknięta) czyści tory; inaczej wygasza mapę 9x16."""
        gap = frame_idx - self._last_frame if self._last_frame >= 0 else 1
        if gap > self.max_miss:
            self._tracks.clear()
            self.spatial_prob_grid.fill(0.0)
        else:
            np.multiply(self.spatial_prob_grid, self.cfg.grid_decay ** gap, out=self.spatial_prob_grid)
        self._last_frame = frame_idx
        self._gx += ego_dx
        self._gy += ego_dy

    # ---------------------------------------------------------------- tracking
    def _associate(self, c: int, dets: list[Detection], frame_idx: int, ego_dx: float, ego_dy: float) -> None:
        """Dopasowanie plam do torów koloru `c`, dryf niedopasowanych, nowe tory, próbki jasności."""
        tracks = [t for t in self._tracks.values() if t.color == c]
        used_t, used_d = self._match(tracks, dets, frame_idx, ego_dx, ego_dy)
        for i, t in enumerate(tracks):
            if i not in used_t:
                self._coast(t, ego_dx, ego_dy)
        tracks += self._spawn(c, [d for i, d in enumerate(dets) if i not in used_d], frame_idx)
        for t in tracks:
            self._sample(t)

    def _match(self, tracks: list[TrackState], dets: list[Detection], frame_idx: int,
               ego_dx: float, ego_dy: float) -> tuple[set[int], set[int]]:
        """Zachłanne dopasowanie najbliższych par w bramce wokół predykcji."""
        used_t: set[int] = set()
        used_d: set[int] = set()
        for dist, ti, di in sorted(self._pairs(tracks, dets, ego_dx, ego_dy)):
            if ti not in used_t and di not in used_d:
                used_t.add(ti)
                used_d.add(di)
                self._update_matched(tracks[ti], dets[di], dist, frame_idx)
        return used_t, used_d

    def _pairs(self, tracks: list[TrackState], dets: list[Detection], ego_dx: float,
               ego_dy: float) -> list[tuple[float, int, int]]:
        """Pary (odległość, tor, plama) mieszczące się w bramce predykcji."""
        cfg, ego = self.cfg, math.hypot(ego_dx, ego_dy)
        pairs = []
        for ti, t in enumerate(tracks):
            px, py = t.x + t.dx + ego_dx, t.y + t.dy + ego_dy
            gate = (max(cfg.gate_radius_min, cfg.gate_radius_size_mult * max(t.w, t.h))
                    + cfg.gate_radius_vel_mult * math.hypot(t.dx, t.dy) + cfg.gate_radius_ego_mult * ego)
            for di, d in enumerate(dets):
                dist = math.hypot(d.x - px, d.y - py)
                if dist <= gate:
                    pairs.append((dist, ti, di))
        return pairs

    def _update_matched(self, t: TrackState, d: Detection, dist: float, frame_idx: int) -> None:
        """Nowa obserwacja: prędkość własna liczona w układzie stabilizowanym (bez ego-motion)."""
        a, va = self.cfg.track_ema_alpha, self.cfg.velocity_ema_alpha
        sx, sy = d.x - self._gx, d.y - self._gy
        gap = max(1, frame_idx - t.last_obs_frame)
        vx, vy = (sx - t.last_sx) / gap, (sy - t.last_sy) / gap
        t.dx, t.dy = (vx, vy) if t.hits == 1 else ((1 - va) * t.dx + va * vx, (1 - va) * t.dy + va * vy)
        t.resid_ema = (1 - a) * t.resid_ema + a * dist
        t.w, t.h = (1 - a) * t.w + a * d.w, (1 - a) * t.h + a * d.h
        t.sat_ema = (1 - a) * t.sat_ema + a * d.sat
        t.val_ema = (1 - a) * t.val_ema + a * d.val
        t.bg_ema = (1 - a) * t.bg_ema + a * d.bg
        t.x, t.y, t.last_sx, t.last_sy, t.last_obs_frame = d.x, d.y, sx, sy, frame_idx
        if t.miss > 0:                                   # [motion-verify] powrót po ciemnej fazie = zapalenie
            t.record_flash(frame_idx, sx, sy, self.cfg.mv_history_flashes)
        t.hits += 1
        t.core_hits += int(d.has_core)
        t.miss = 0

    def _coast(self, t: TrackState, ego_dx: float, ego_dy: float) -> None:
        """Ciemna faza stroboskopu: tor dryfuje z własną prędkością + ruchem kamery."""
        t.x += t.dx + ego_dx
        t.y += t.dy + ego_dy
        t.dx *= self.cfg.coast_decay
        t.dy *= self.cfg.coast_decay
        t.miss += 1

    def _spawn(self, c: int, dets: list[Detection], frame_idx: int) -> list[TrackState]:
        """Nowe tory dla niedopasowanych plam (z limitem liczby torów)."""
        new = []
        for d in dets:
            if len(self._tracks) >= self.cfg.max_tracks:
                break
            t = TrackState(self._next_id, c, d, frame_idx, self.window, self._gx, self._gy)
            self._tracks[t.tid] = t
            self._next_id += 1
            new.append(t)
        return new

    def _sample(self, t: TrackState) -> None:
        """Jasność toru w tej klatce – również w ciemnej fazie (wtedy ~0)."""
        cfg = self.cfg
        hw = max(cfg.sample_box_min_px, int(cfg.sample_box_mult * t.w + 1))
        hh = max(cfg.sample_box_min_px, int(cfg.sample_box_mult * t.h + 1))
        val = self.blobs.sample(t.color, t.x, t.y, hw, hh)
        if val is None:
            t.miss = self.max_miss + 1                  # wyjechał poza pas roboczy
        t.push_sample(val or 0.0)

    # ---------------------------------------------------------------- ocena
    def _analyze_live(self) -> list[TrackState]:
        """Usuwa wygasłe tory, analizuje pozostałe."""
        for tid in [tid for tid, t in self._tracks.items() if t.miss > self.max_miss]:
            del self._tracks[tid]
        live = list(self._tracks.values())
        for t in live:
            self.scorer.analyze(t)
        return live

    def _aggregate(self, live: list[TrackState]) -> float:
        """Pewność klatki liczona PO GRUPACH (belka = jeden pojazd); przypadkowe migotania się nie sumują."""
        groups: dict[int, list[tuple[TrackState, float]]] = {}
        dark = self.cfg.dark_frame_factor
        for t in live:
            if t.is_reflection:
                continue                                    # odbicie: zero wkładu
            p = t.prob * (dark + (1.0 - dark) * t.lit)      # szczyt błysku > ciemna przerwa
            groups.setdefault(t.group if t.group >= 0 else -t.tid, []).append((t, p))
            self._paint_grid(t, p)
        self.p_emergency = max((self._group_emergency(m) for m in groups.values()), default=0.0)
        self.p_amber = max((p for m in groups.values() for t, p in m if t.color == AMBER), default=0.0)
        return 1.0 - (1.0 - self.p_emergency) * (1.0 - self.cfg.amber_weight * self.p_amber)

    def _group_emergency(self, members: list[tuple[TrackState, float]]) -> float:
        """Niebiesko-czerwona część grupy: noisy-OR najlepszych lamp + bonus za oba kolory."""
        cfg = self.cfg
        q = 1.0
        weighted = (p * cfg.color_frame_weight[COLOR_KEYS[t.color]] for t, p in members if t.color != AMBER)
        for p in sorted(weighted, reverse=True)[: cfg.group_top_k]:
            q *= 1.0 - p
        colors = {t.color for t, p in members if p > cfg.blue_red_min_prob}
        if BLUE in colors and RED in colors:
            q *= 1.0 - cfg.blue_red_bonus
        return 1.0 - q

    def _paint_grid(self, t: TrackState, p: float) -> None:
        """Wpisuje pewność toru do komórki mapy 9x16 (i słabiej do sąsiadów)."""
        if p <= self.cfg.grid_min_prob:
            return
        grid = self.spatial_prob_grid
        r = min(GRID_ROWS - 1, max(0, int((t.y + self.y_off) / self.proc_h * GRID_ROWS)))
        c = min(GRID_COLS - 1, max(0, int(t.x / self.proc_w * GRID_COLS)))
        grid[r, c] = max(grid[r, c], p)
        half = self.cfg.grid_neighbor_factor * p
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < GRID_ROWS and 0 <= cc < GRID_COLS:
                grid[rr, cc] = max(grid[rr, cc], half)

    # ---------------------------------------------------------------- wyjście
    def snapshot_tracks(self, min_prob: float) -> tuple[LightTrack, ...]:
        """Niemutowalne migawki torów (posortowane malejąco po track_prob)."""
        out = [self._snapshot(t) for t in self._tracks.values() if t.prob >= min_prob]
        out.sort(key=lambda lt: lt.track_prob, reverse=True)
        return tuple(out)

    def _snapshot(self, t: TrackState) -> LightTrack:
        name = COLOR_NAMES[t.color]
        iw, ih = 1.0 / self.proc_w, 1.0 / self.proc_h
        return LightTrack(
            track_id=t.tid, color=name, category=COLOR_CATEGORY[name],
            cx_norm=t.x * iw, cy_norm=(t.y + self.y_off) * ih, w_norm=t.w * iw, h_norm=t.h * ih,
            dx=t.dx, dy=t.dy, hz=t.hz, fft_hz=t.fft_hz, spectral_purity=t.purity, spectral_snr=t.snr,
            is_multi_flash=t.multi_flash, crest_factor=t.crest, halo_saturation=t.sat_ema,
            halo_value=t.val_ema, halo_isolation=max(0.0, 1.0 - t.bg_ema), duty_cycle=t.duty,
            motion_coherence=t.motion, is_paired_lightbar=t.group >= 0, lightbar_group_id=t.group,
            wigwag_corr=t.wigwag_r, is_reflection=t.is_reflection, track_prob=t.prob,
            age_frames=t.age, hits=t.hits, missed_frames=t.miss,
            flash_count=t.flashes, path_rms_px=t.path_rms, motion_verification=t.motion_verif,
        )
