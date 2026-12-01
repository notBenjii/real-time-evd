"""Generuje sztuczny film testowy: „pojazd” z migającym kogutem + kierunkowskaz.

Do testów i smoke testu, gdy nie ma prawdziwych nagrań.
Kogut miga w przedziale [beacon_start_s, beacon_end_s] – można to porównać z wynikiem.

Zapisuje też etykiety labels/<film>.json, więc od razu działa ewaluacja:
  python -m src.pipeline.run_video videos/synthetic.mp4 && python scripts/eval_video.py latest

Uruchom: python scripts/make_synthetic_video.py videos/synthetic.mp4
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.labels import Interval, VideoLabels, save_labels  # noqa: E402

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 640, 360
VEHICLE = (250, 160, 390, 260)          # x_min, y_min, x_max, y_max
BEACON_LEFT = (285, 145, 315, 160)
BEACON_RIGHT = (325, 145, 355, 160)
BLINKER = (100, 300, 115, 310)


def draw_frame(t: float, beacon_start_s: float, beacon_end_s: float) -> np.ndarray:
    """Rysuje jedną klatkę dla czasu t (sekundy)."""
    frame = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
    cv2.rectangle(frame, (0, 220), (WIDTH, HEIGHT), (80, 80, 80), -1)            # droga
    cv2.rectangle(frame, VEHICLE[:2], VEHICLE[2:], (200, 200, 200), -1)          # pojazd
    cv2.rectangle(frame, (VEHICLE[0], 140), (VEHICLE[2] - 20, VEHICLE[1]), (180, 180, 180), -1)
    if beacon_start_s <= t < beacon_end_s:
        phase = int(t * 8) % 2                                                     # 4 Hz, naprzemiennie
        left_color, right_color = ((255, 60, 0), (40, 40, 90)) if phase else ((90, 40, 40), (0, 0, 255))
        cv2.rectangle(frame, BEACON_LEFT[:2], BEACON_LEFT[2:], left_color, -1)
        cv2.rectangle(frame, BEACON_RIGHT[:2], BEACON_RIGHT[2:], right_color, -1)
    if int(t * 3) % 2:                                                             # kierunkowskaz 1.5 Hz
        cv2.rectangle(frame, BLINKER[:2], BLINKER[2:], (0, 170, 255), -1)
    return frame


def make_synthetic_video(path: Path, seconds: float = 6.0, fps: float = 30.0,
                         beacon_start_s: float = 2.0, beacon_end_s: float = 5.0) -> Path:
    """Zapisuje film MP4 i zwraca jego ścieżkę."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    for i in range(int(seconds * fps)):
        writer.write(draw_frame(i / fps, beacon_start_s, beacon_end_s))
    writer.release()
    log.info("Zapisano %s (%.1f s, kogut %.1f–%.1f s)", path, seconds, beacon_start_s, beacon_end_s)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("videos/synthetic.mp4"))
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--labels", type=Path, default=Path("labels"), help="katalog etykiet")
    args = parser.parse_args()
    make_synthetic_video(args.output, args.seconds, args.fps)
    labels = VideoLabels(args.output.name, "positive", [Interval(2.0, 5.0)])   # jak domyślne beacon_*_s
    log.info("Etykiety: %s", save_labels(labels, args.labels / f"{args.output.stem}.json"))
