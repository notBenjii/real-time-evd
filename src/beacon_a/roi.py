"""Etap 3 – ciągłe zdarzenia (active_event_id) i kwadratowy wycinek ROI dla modelu.

ROI: skupisko torów wokół najsilniejszego światła (bez odbić), rozszerzone mocniej w DÓŁ
(sylwetka auta pod belką), potem kwadrat 1:1 w natywnych pikselach o boku ≥ min_side
(albo min(W, H), gdy kadr jest mniejszy) przesunięty tak, by mieścił się w kadrze.
"""
from __future__ import annotations

from .contracts import LightTrack
from .pre_ai_config import PreAIConfig

Rect = tuple[float, float, float, float]


class EventAggregator:
    """Numeruje ciągłe zdarzenia: przerwa dłuższa niż gap_frames = nowe zdarzenie."""

    __slots__ = ("threshold", "gap_frames", "event_id", "_last_hit")

    def __init__(self, threshold: float, gap_frames: int) -> None:
        self.threshold, self.gap_frames = threshold, gap_frames
        self.event_id, self._last_hit = 0, -1

    def update(self, frame_idx: int, prob: float) -> int:
        """Id bieżącego zdarzenia albo −1, gdy żadne nie trwa."""
        if prob >= self.threshold:
            if self._last_hit < 0 or frame_idx - self._last_hit > self.gap_frames:
                self.event_id += 1
            self._last_hit = frame_idx
            return self.event_id
        if self._last_hit >= 0 and frame_idx - self._last_hit <= self.gap_frames:
            return self.event_id
        return -1


def compute_ai_roi(tracks: tuple[LightTrack, ...], native_w: int, native_h: int,
                   cfg: PreAIConfig) -> tuple[Rect, tuple[int, int, int, int]]:
    """(roi_norm, roi_px) – kwadratowy wycinek dla modelu w natywnych pikselach."""
    lights = _light_bounds(_select(tracks, native_w, native_h, cfg), native_w, native_h)
    ex1, ey1, ex2, ey2 = _expand(lights, native_w, native_h, cfg)
    side = min(max(ex2 - ex1, ey2 - ey1, float(cfg.ai_crop_min_side_px)), float(native_w), float(native_h))
    side_i = int(side)
    sx1 = 0.5 * (ex1 + ex2) - 0.5 * side
    sy1 = min(0.5 * (ey1 + ey2) - 0.5 * side, lights[1] - cfg.roi_light_top_margin * (lights[3] - lights[1]))
    x0 = int(round(min(max(sx1, 0.0), native_w - side_i)))
    y0 = int(round(min(max(sy1, 0.0), native_h - side_i)))
    px = (x0, y0, x0 + side_i, y0 + side_i)
    return (px[0] / native_w, px[1] / native_h, px[2] / native_w, px[3] / native_h), px


def _select(tracks: tuple[LightTrack, ...], native_w: int, native_h: int, cfg: PreAIConfig) -> list[LightTrack]:
    """Najsilniejszy tor (bez odbić) + pewne tory w jego otoczeniu."""
    src = [t for t in tracks if not t.is_reflection]
    if not src:
        return []
    anchor = max(src, key=lambda t: t.track_prob)
    rad = cfg.roi_cluster_frac * cfg.ai_crop_min_side_px
    ax, ay = anchor.cx_norm * native_w, anchor.cy_norm * native_h
    return [anchor] + [t for t in src if t is not anchor and t.track_prob >= cfg.roi_track_min_prob
                       and abs(t.cx_norm * native_w - ax) <= rad and abs(t.cy_norm * native_h - ay) <= rad]


def _light_bounds(sel: list[LightTrack], native_w: int, native_h: int) -> Rect:
    """Prostokąt obejmujący wybrane światła (piksele); bez torów – środek kadru."""
    if not sel:
        return 0.5 * native_w, 0.5 * native_h, 0.5 * native_w, 0.5 * native_h
    boxes = [t.bbox_norm for t in sel]
    return (min(b[0] for b in boxes) * native_w, min(b[1] for b in boxes) * native_h,
            max(b[2] for b in boxes) * native_w, max(b[3] for b in boxes) * native_h)


def _expand(lights: Rect, native_w: int, native_h: int, cfg: PreAIConfig) -> Rect:
    """Rozszerzenie: na boki umiarkowanie, w górę mało, w dół mocno (pojazd pod kogutem)."""
    x1, y1, x2, y2 = lights
    bw, bh = max(x2 - x1, cfg.roi_min_light_px), max(y2 - y1, cfg.roi_min_light_px)
    s = max(bw, bh)
    pad_x = cfg.roi_pad_x_bw * bw + cfg.roi_pad_x_s * s
    pad_up = cfg.roi_pad_up_bh * bh + cfg.roi_pad_up_h * native_h
    pad_down = max(cfg.roi_pad_down_bw * bw, cfg.roi_pad_down_s * s) + cfg.roi_pad_down_h * native_h
    return x1 - pad_x, y1 - pad_up, x2 + pad_x, y2 + pad_down
