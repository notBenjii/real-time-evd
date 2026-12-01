"""Oznaczanie przedziałów migania koguta na nagraniu (OpenCV, kilka minut na film).

Klawisze:
  spacja     odtwarzanie / pauza          ,  .   klatka wstecz / naprzód
  j  l       skok o evaluation.label_seek_s   s    POCZĄTEK przedziału (kogut zaczyna migać)
  f          pierwszy widoczny błysk (opcjonalnie, domyślnie = początek)
  e          KONIEC przedziału (zapisuje go)  u    usuń ostatni przedział
  c          zmień kategorię nagrania     w    zapisz     q / Esc   zapisz i wyjdź

Wynik: labels/<film>.json (format w src/eval/labels.py). Istniejący plik jest wczytywany, więc
można poprawiać wcześniejsze oznaczenia.

Uruchom: python scripts/label_intervals.py videos/film.mp4
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import CATEGORIES, Interval, VideoLabels, load_labels, save_labels  # noqa: E402

log = logging.getLogger(__name__)
WINDOW = "label_intervals"
DISPLAY_HEIGHT = 720          # podgląd zmniejszany do tej wysokości (tylko wyświetlanie)
TEXT_COLOR, OPEN_COLOR, DONE_COLOR = (255, 255, 255), (0, 200, 255), (0, 0, 255)


class LabelSession:
    """Stan oznaczania: bieżąca klatka, otwarty przedział, gotowe etykiety."""

    def __init__(self, video: Path, labels: VideoLabels, seek_s: float, path: Path) -> None:
        self.path = path                 # plik labels/<film>.json
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"Nie mogę otworzyć {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.labels, self.seek_frames = labels, max(1, round(seek_s * self.fps))
        self.frame_id, self.playing = 0, False
        self.open_start: float | None = None
        self.open_flash: float | None = None
        self.frame: np.ndarray | None = None

    @property
    def t(self) -> float:
        return self.frame_id / self.fps

    def read(self, frame_id: int) -> None:
        """Ustawia i wczytuje klatkę (z ograniczeniem do zakresu filmu)."""
        frame_id = int(np.clip(frame_id, 0, max(self.total - 1, 0)))
        if frame_id != self.frame_id + 1 or self.frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = self.cap.read()
        if ok:
            self.frame_id, self.frame = frame_id, frame
        else:
            self.playing = False

    def handle_key(self, key: int) -> bool:
        """Obsługa klawisza; False = koniec pracy."""
        char = chr(key) if 0 <= key < 256 else ""
        moves = {",": -1, ".": 1, "j": -self.seek_frames, "l": self.seek_frames}
        if char in moves:
            self.playing = False
            self.read(self.frame_id + moves[char])
        elif char == " ":
            self.playing = not self.playing
        elif char in "sfeuc":
            self._edit(char)
        elif char == "w":
            self.save()
        return not (char == "q" or key == 27)

    def _edit(self, char: str) -> None:
        """Zmiany etykiet: początek / błysk / koniec / cofnij / kategoria."""
        if char == "s":
            self.open_start, self.open_flash = self.t, None
        elif char == "f":
            self.open_flash = self.t
        elif char == "e" and self.open_start is not None:
            start, end = sorted((self.open_start, self.t))
            self.labels.intervals.append(Interval(round(start, 3), round(end, 3),
                                                  None if self.open_flash is None else round(self.open_flash, 3)))
            self.open_start = self.open_flash = None
        elif char == "u" and self.labels.intervals:
            self.labels.intervals.pop()
        elif char == "c":
            index = CATEGORIES.index(self.labels.category)
            self.labels.category = CATEGORIES[(index + 1) % len(CATEGORIES)]

    def save(self) -> None:
        self.labels.intervals.sort(key=lambda i: i.start_s)
        log.info("Zapisano %s", save_labels(self.labels, self.path))


def draw_overlay(session: LabelSession) -> np.ndarray:
    """Klatka z paskiem czasu, przedziałami i podpowiedzią klawiszy."""
    frame = session.frame
    scale = min(1.0, DISPLAY_HEIGHT / frame.shape[0])
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    height, width = view.shape[:2]
    active = session.labels.is_positive(session.t) or session.open_start is not None
    status = f"{session.t:7.2f} s  klatka {session.frame_id}/{session.total}  [{session.labels.category}]"
    if session.open_start is not None:
        status += f"  OTWARTY od {session.open_start:.2f} s"
    cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, OPEN_COLOR if active else TEXT_COLOR, 2)
    cv2.putText(view, "spacja , . j l | s f e u | c w q", (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                TEXT_COLOR, 1)
    _draw_timeline(view, session, width, height)
    return view


def _draw_timeline(view: np.ndarray, session: LabelSession, width: int, height: int) -> None:
    """Pasek na dole: przedziały (czerwone), otwarty przedział (pomarańczowy), pozycja (biała)."""
    duration = max(session.total / session.fps, 1e-6)
    y0, y1 = height - 22, height - 8
    cv2.rectangle(view, (0, y0), (width, y1), (60, 60, 60), -1)
    to_x = lambda t: int(width * t / duration)  # noqa: E731
    for interval in session.labels.intervals:
        cv2.rectangle(view, (to_x(interval.start_s), y0), (to_x(interval.end_s), y1), DONE_COLOR, -1)
    if session.open_start is not None:
        cv2.rectangle(view, (to_x(session.open_start), y0), (to_x(session.t), y1), OPEN_COLOR, -1)
    cv2.line(view, (to_x(session.t), y0 - 4), (to_x(session.t), y1 + 4), TEXT_COLOR, 2)


def run(video: Path, labels_dir: Path, seek_s: float) -> None:
    """Pętla okna: odtwarzanie w tempie nagrania albo oczekiwanie na klawisz."""
    path = labels_dir / f"{video.stem}.json"
    labels = load_labels(path) if path.exists() else VideoLabels(video.name)
    session = LabelSession(video, labels, seek_s, path)
    session.read(0)
    while True:
        cv2.imshow(WINDOW, draw_overlay(session))
        key = cv2.waitKey(max(1, int(1000 / session.fps)) if session.playing else 0) & 0xFF
        if key != 255 and not session.handle_key(key):
            break
        if session.playing:
            session.read(session.frame_id + 1)
    session.save()
    cv2.destroyAllWindows()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path, default=resolve_path(config["paths"]["labels"]))
    args = parser.parse_args()
    run(args.video, args.labels, config["evaluation"]["label_seek_s"])


if __name__ == "__main__":
    main()
