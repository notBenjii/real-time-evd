"""Oznaczanie przedziałów migania koguta na nagraniu (OpenCV, kilka minut na film).

Klawisze:
  spacja     odtwarzanie / pauza          ,  .   klatka wstecz / naprzód
  + -        tempo odtwarzania (1x 2x 4x 8x 16x)
  j  l       skok o evaluation.label_seek_s   J  L   skok o evaluation.label_seek_long_s
  m  M       następny / poprzedni PODEJRZANY moment (część A skanuje film w tle – żółte kreski)
  klik       w pasek czasu na dole = skok w to miejsce
  s          POCZĄTEK przedziału (kogut zaczyna migać)
  f          pierwszy widoczny błysk (opcjonalnie, domyślnie = początek)
  e          KONIEC przedziału (zapisuje go)  u    usuń ostatni przedział
  c          zmień kategorię nagrania     w    zapisz     q / Esc   zapisz i wyjdź
  n  h       SZYBKO: cały film bez koguta – negative / hard_negative_dashcam, zapisz i wyjdź
             (działa tylko, gdy nie ma żadnego przedziału)

Przy długim filmie bez koguta: poczekaj chwilę na skan części A, obejrzyj podejrzane momenty
(m), a jeśli to nie koguty – n albo h.

Wynik: labels/<film>.json (format w src/eval/labels.py). Istniejący plik jest wczytywany, więc
można poprawiać wcześniejsze oznaczenia.

Uruchom: python scripts/label_intervals.py videos/film.mp4
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import CATEGORIES, Interval, VideoLabels, load_labels, save_labels  # noqa: E402
from src.eval.suspects import SuspectScanner  # noqa: E402

log = logging.getLogger(__name__)
WINDOW = "label_intervals"
DISPLAY_HEIGHT = 720          # podgląd zmniejszany do tej wysokości (tylko wyświetlanie)
TEXT_COLOR, OPEN_COLOR, DONE_COLOR = (255, 255, 255), (0, 200, 255), (0, 0, 255)
SUSPECT_COLOR = (0, 255, 255)
TIMELINE_H = 22               # wysokość strefy klikania nad dolną krawędzią


class LabelSession:
    """Stan oznaczania: bieżąca klatka, otwarty przedział, gotowe etykiety, tempo, skan części A."""

    def __init__(self, video: Path, labels: VideoLabels, params: dict[str, Any], path: Path) -> None:
        self.path = path                 # plik labels/<film>.json
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"Nie mogę otworzyć {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.labels = labels
        self.seek_frames = max(1, round(params["label_seek_s"] * self.fps))
        self.long_seek_frames = max(1, round(params["label_seek_long_s"] * self.fps))
        self.speeds, self.speed_index = params["label_speeds"], 0
        self.frame_id, self.playing = 0, False
        self.open_start: float | None = None
        self.open_flash: float | None = None
        self.frame: np.ndarray | None = None
        self.scanner: SuspectScanner | None = None
        self.message = ""

    @property
    def t(self) -> float:
        return self.frame_id / self.fps

    @property
    def speed(self) -> int:
        return self.speeds[self.speed_index]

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

    def advance(self) -> None:
        """Krok odtwarzania: przy tempie N pomijamy N-1 klatek (grab bez konwersji = szybko)."""
        for _ in range(self.speed - 1):
            if not self.cap.grab():
                self.playing = False
                return
            self.frame_id += 1
        self.read(self.frame_id + 1)

    def seek_time(self, t: float) -> None:
        self.playing = False
        self.read(round(t * self.fps))

    def handle_key(self, key: int) -> bool:
        """Obsługa klawisza; False = koniec pracy."""
        char = chr(key) if 0 <= key < 256 else ""
        moves = {",": -1, ".": 1, "j": -self.seek_frames, "l": self.seek_frames,
                 "J": -self.long_seek_frames, "L": self.long_seek_frames}
        if char in moves:
            self.playing = False
            self.read(self.frame_id + moves[char])
        elif char == " ":
            self.playing = not self.playing
        elif char in "+=-":
            step = -1 if char == "-" else 1
            self.speed_index = int(np.clip(self.speed_index + step, 0, len(self.speeds) - 1))
        elif char in "mM":
            self._jump_suspect(1 if char == "m" else -1)
        elif char in "nh":
            return not self._quick_negative(char)
        elif char in "sfeuc":
            self._edit(char)
        elif char == "w":
            self.save()
        return not (char == "q" or key == 27)

    def _jump_suspect(self, direction: int) -> None:
        """Skok do następnego / poprzedniego podejrzanego momentu (0,5 s przed nim)."""
        moments = self.scanner.moments if self.scanner else []
        starts = [start for start, _ in moments]
        target = (next((s for s in starts if s > self.t + 0.6), None) if direction > 0
                  else next((s for s in reversed(starts) if s < self.t - 0.6), None))
        if target is None:
            self.message = "brak dalszych podejrzanych momentów" + ("" if self.scanner and self.scanner.done
                                                                    else " (skan trwa)")
            return
        self.seek_time(max(0.0, target - 0.5))

    def _quick_negative(self, char: str) -> bool:
        """n / h: cały film bez koguta. True = zapisz i wyjdź."""
        if self.labels.intervals or self.open_start is not None:
            self.message = "są przedziały – n/h tylko dla filmu BEZ koguta (u = usuń przedział)"
            return False
        self.labels.category = "negative" if char == "n" else "hard_negative_dashcam"
        return True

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
        log.info("Zapisano %s [%s]", save_labels(self.labels, self.path), self.labels.category)


def draw_overlay(session: LabelSession) -> np.ndarray:
    """Klatka z paskiem czasu, przedziałami, podejrzanymi momentami i podpowiedzią klawiszy."""
    frame = session.frame
    scale = min(1.0, DISPLAY_HEIGHT / frame.shape[0])
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    height, width = view.shape[:2]
    active = session.labels.is_positive(session.t) or session.open_start is not None
    status = (f"{session.t:7.2f} s  klatka {session.frame_id}/{session.total}  [{session.labels.category}]"
              f"  tempo {session.speed}x")
    if session.open_start is not None:
        status += f"  OTWARTY od {session.open_start:.2f} s"
    cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, OPEN_COLOR if active else TEXT_COLOR, 2)
    cv2.putText(view, _scan_status(session), (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, SUSPECT_COLOR, 1)
    if session.message:
        cv2.putText(view, session.message, (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, OPEN_COLOR, 1)
    cv2.putText(view, "spacja + - , . j l J L | m M = podejrzane | klik w pasek | s f e u | c w q | n h = bez koguta",
                (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
    _draw_timeline(view, session, width, height)
    return view


def _scan_status(session: LabelSession) -> str:
    scanner = session.scanner
    if scanner is None:
        return ""
    count = len(scanner.moments)
    if scanner.error:
        return f"skan części A: błąd ({scanner.error[:60]})"
    if scanner.done:
        return f"część A: {count} podejrzanych momentów (m = następny)"
    return f"część A skanuje film: {100 * scanner.progress:.0f}%, na razie {count} podejrzanych"


def _draw_timeline(view: np.ndarray, session: LabelSession, width: int, height: int) -> None:
    """Pasek na dole: przedziały (czerwone), otwarty (pomarańczowy), podejrzane (żółte), pozycja (biała)."""
    duration = max(session.total / session.fps, 1e-6)
    y0, y1 = height - TIMELINE_H, height - 8
    cv2.rectangle(view, (0, y0), (width, y1), (60, 60, 60), -1)
    to_x = lambda t: int(width * t / duration)  # noqa: E731
    for start, end in (session.scanner.moments if session.scanner else []):
        cv2.rectangle(view, (to_x(start), y0), (max(to_x(end), to_x(start) + 2), y0 + 5), SUSPECT_COLOR, -1)
    for interval in session.labels.intervals:
        cv2.rectangle(view, (to_x(interval.start_s), y0 + 5), (to_x(interval.end_s), y1), DONE_COLOR, -1)
    if session.open_start is not None:
        cv2.rectangle(view, (to_x(session.open_start), y0 + 5), (to_x(session.t), y1), OPEN_COLOR, -1)
    cv2.line(view, (to_x(session.t), y0 - 4), (to_x(session.t), y1 + 4), TEXT_COLOR, 2)


def on_mouse(event: int, x: int, y: int, _flags: int, session: LabelSession) -> None:
    """Klik w pasek czasu (dół okna) = skok w to miejsce filmu."""
    if event != cv2.EVENT_LBUTTONDOWN or session.frame is None:
        return
    scale = min(1.0, DISPLAY_HEIGHT / session.frame.shape[0])
    height, width = int(session.frame.shape[0] * scale), int(session.frame.shape[1] * scale)
    if y >= height - TIMELINE_H - 10:
        session.seek_time(x / max(width, 1) * session.total / session.fps)


def run(video: Path, labels_dir: Path, params: dict[str, Any], config: dict[str, Any]) -> None:
    """Pętla okna: odtwarzanie w wybranym tempie albo oczekiwanie na klawisz."""
    path = labels_dir / f"{video.stem}.json"
    labels = load_labels(path) if path.exists() else VideoLabels(video.name)
    session = LabelSession(video, labels, params, path)
    session.scanner = SuspectScanner(video, config, params["suspect_min_prob"], params["suspect_gap_s"],
                                     params["suspect_min_duration_s"])
    session.scanner.start()
    session.read(0)
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse, session)
    while True:
        cv2.imshow(WINDOW, draw_overlay(session))
        # w pauzie odświeżamy co 200 ms, żeby było widać postęp skanu części A
        key = cv2.waitKey(max(1, int(1000 / session.fps)) if session.playing else 200) & 0xFF
        if key != 255:
            session.message = ""
            if not session.handle_key(key):
                break
        if session.playing:
            session.advance()
    session.scanner.stop()
    session.save()
    cv2.destroyAllWindows()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path, default=resolve_path(config["paths"]["labels"]))
    args = parser.parse_args()
    run(args.video, args.labels, config["evaluation"], config)


if __name__ == "__main__":
    main()
