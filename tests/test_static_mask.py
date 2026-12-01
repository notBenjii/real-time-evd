"""Testy maski statycznej: pas dolny, prostokąty z configu, automatyczne OSD."""
import cv2
import numpy as np
from src.config import load_config, merge_overrides
from src.pipeline.static_mask import StaticMask
from src.types import Box

CFG = load_config()
W, H, FPS = 960, 540, 30
OSD = Box(20, 15, 380, 50)


def dashcam_frame(i: int, moving: bool = True) -> np.ndarray:
    """Tekstura „drogi” przesuwająca się z kamerą + nieruchomy OSD z tykającym zegarem."""
    rng = np.random.default_rng(0)
    texture = cv2.resize(rng.integers(0, 255, (60, 120), np.uint8), (W + 400, H), interpolation=cv2.INTER_LINEAR)
    shift = (i * 7) % 400 if moving else 0
    frame = cv2.cvtColor(np.ascontiguousarray(texture[:, shift:shift + W]), cv2.COLOR_GRAY2BGR)
    text = f"2026-12-01 12:00:{(i // FPS) % 60:02d}  87 km/h"
    cv2.putText(frame, text, (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def run_mask(cfg, frames=150, moving=True):
    mask = StaticMask(cfg["static_mask"], FPS)
    for i in range(frames):
        mask.update(dashcam_frame(i, moving), i)
    return mask


def test_bottom_band_and_rects_from_config():
    cfg = merge_overrides(CFG, {"static_mask.auto_osd.enabled": False, "static_mask.rects": [[0.9, 0, 1, 0.1]]})
    mask = run_mask(cfg, frames=1)
    assert mask.contains(Box(400, 530, 410, 538))          # dolne 8%
    assert mask.contains(Box(900, 10, 910, 20))            # prostokąt z configu
    assert not mask.contains(Box(400, 200, 410, 210))


def test_auto_osd_found_while_camera_moves():
    mask = run_mask(CFG)
    assert mask.finished and mask.osd_boxes
    assert any(b.iou(OSD) > 0.4 for b in mask.osd_boxes), [b.to_list() for b in mask.osd_boxes]
    assert mask.contains(Box(330, 25, 340, 35))            # cyfry sekund (zmieniają się) też w masce
    assert not mask.contains(Box(480, 250, 490, 260))      # środek kadru wolny


def test_no_osd_when_car_stands_still():
    mask = run_mask(CFG, frames=200, moving=False)         # dłużej niż max_analysis_s
    assert mask.finished and mask.osd_boxes == []          # bez ruchu sceny nie zgadujemy


def test_disabled_mask_is_empty():
    mask = run_mask(merge_overrides(CFG, {"static_mask.enabled": False}), frames=5)
    assert not mask.array.any()


def test_update_is_idempotent_per_frame():
    mask = StaticMask(CFG["static_mask"], FPS)
    mask.update(dashcam_frame(0), 0)
    mask.update(dashcam_frame(0), 0)
    assert mask._moving_samples == 0 and mask._prev is not None
