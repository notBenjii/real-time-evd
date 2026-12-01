"""Generuje sztuczny film testowy: „pojazd” z migającym kogutem + kierunkowskaz.

Do testów i smoke testu, gdy nie ma prawdziwych nagrań.
Kogut miga w przedziale [beacon_start_s, beacon_end_s] – można to porównać z wynikiem.

Zapisuje też etykiety labels/<film>.json, więc od razu działa ewaluacja:
  python -m src.pipeline.run_video videos/synthetic.mp4 && python scripts/eval_video.py latest

Wariant nocny (--night): ciemna scena (średnia jasność < progu nocy części A), koguty dalej
jasne. Tylko w nocy kaskada wolno szacuje ramkę pojazdu z koguta (`cascade.fallback_box`),
a „pojazd” z prostokątów nie jest dla YOLO pojazdem – więc to jedyny syntetyczny film, który
daje alarm przy DOMYŚLNYM configu (smoke test: scripts/offline_smoke_test.sh).

Rozmiar (--size 1920x1080): scena rysowana w 640x360 i skalowana – do pomiaru FPS w rozdzielczości
prawdziwej kamery (scripts/demo_check.sh).

Uruchom: python scripts/make_synthetic_video.py videos/synthetic.mp4
         python scripts/make_synthetic_video.py videos/synthetic_night.mp4 --night
         python scripts/make_synthetic_video.py videos/synthetic_night_1080p.mp4 --night --size 1920x1080 --seconds 18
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
# Jasność (szarość) elementów sceny: dzień/zmierzch i noc (noc: średnia jasność klatki ~25)
PALETTES = {
    "day": {"sky": 60, "road": 80, "vehicle": 200, "roof": 180},
    "night": {"sky": 12, "road": 22, "vehicle": 55, "roof": 45},
}


def draw_frame(t: float, beacon_start_s: float, beacon_end_s: float, night: bool = False) -> np.ndarray:
    """Rysuje jedną klatkę dla czasu t (sekundy)."""
    p = PALETTES["night" if night else "day"]
    frame = np.full((HEIGHT, WIDTH, 3), p["sky"], np.uint8)
    cv2.rectangle(frame, (0, 220), (WIDTH, HEIGHT), (p["road"],) * 3, -1)        # droga
    cv2.rectangle(frame, VEHICLE[:2], VEHICLE[2:], (p["vehicle"],) * 3, -1)      # pojazd
    cv2.rectangle(frame, (VEHICLE[0], 140), (VEHICLE[2] - 20, VEHICLE[1]), (p["roof"],) * 3, -1)
    if beacon_start_s <= t < beacon_end_s:
        phase = int(t * 8) % 2                                                     # 4 Hz, naprzemiennie
        left_color, right_color = ((255, 60, 0), (40, 40, 90)) if phase else ((90, 40, 40), (0, 0, 255))
        cv2.rectangle(frame, BEACON_LEFT[:2], BEACON_LEFT[2:], left_color, -1)
        cv2.rectangle(frame, BEACON_RIGHT[:2], BEACON_RIGHT[2:], right_color, -1)
    if int(t * 3) % 2:                                                             # kierunkowskaz 1.5 Hz
        cv2.rectangle(frame, BLINKER[:2], BLINKER[2:], (0, 170, 255), -1)
    return frame


def make_synthetic_video(path: Path, seconds: float = 6.0, fps: float = 30.0,
                         beacon_start_s: float = 2.0, beacon_end_s: float = 5.0, night: bool = False,
                         size: tuple[int, int] = (WIDTH, HEIGHT)) -> Path:
    """Zapisuje film MP4 i zwraca jego ścieżkę. `size` != 640x360 -> klatki skalowane."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        frame = draw_frame(i / fps, beacon_start_s, beacon_end_s, night)
        writer.write(frame if size == (WIDTH, HEIGHT) else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC))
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
    parser.add_argument("--night", action="store_true", help="ciemna scena (alarm przy domyślnym configu)")
    parser.add_argument("--size", default=f"{WIDTH}x{HEIGHT}", help="rozdzielczość, np. 1920x1080")
    args = parser.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))
    make_synthetic_video(args.output, args.seconds, args.fps, night=args.night, size=size)
    labels = VideoLabels(args.output.name, "positive", [Interval(2.0, 5.0)])   # jak domyślne beacon_*_s
    log.info("Etykiety: %s", save_labels(labels, args.labels / f"{args.output.stem}.json"))
