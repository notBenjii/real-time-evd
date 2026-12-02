"""Podgląd na żywo i odtwarzanie wyników (tryby `live` i `replay` w run_video.py).

Zasada: pipeline działa w wątku roboczym i NIGDY nie czeka na okno. Do „skrzynki” (FrameSlot)
wkłada najnowszą gotową klatkę; okno (w głównym wątku – wymóg macOS) pokazuje tylko najnowszą,
więc gdy nie nadąża, gubi klatki podglądu (nie wyniki!).

Okno: cv2.imshow (spacja = pauza, q / Esc = wyjście); gdy OpenCV nie ma GUI – ffplay przez pipe.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)
WINDOW = "real-time-evd"


class RunControl:
    """Sterowanie pipeline'em z okna: pauza i zatrzymanie (sprawdzane w pętli po klatkach)."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.running = threading.Event()
        self.running.set()
        self.paused_s = 0.0           # łączny czas pauzy (dla tempa „realtime”)

    def toggle_pause(self) -> None:
        self.running.clear() if self.running.is_set() else self.running.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.running.set()            # odblokuj ewentualną pauzę

    def wait_if_paused(self) -> bool:
        """Blokuje na pauzie; zwraca False, gdy trzeba kończyć."""
        if not self.running.is_set():
            start = time.perf_counter()
            self.running.wait()
            self.paused_s += time.perf_counter() - start
        return not self.stop_event.is_set()


class Pacer:
    """Tempo przetwarzania: „max” = jak najszybciej, „realtime” = tempo nagrania wg PTS."""

    def __init__(self, pace: str) -> None:
        if pace not in ("max", "realtime"):
            raise ValueError(f"pace musi być 'max' albo 'realtime', jest '{pace}'")
        self.realtime = pace == "realtime"
        self.t0: float | None = None
        self.ts0 = 0.0

    def wait(self, timestamp_s: float, paused_s: float = 0.0) -> None:
        """Czeka, aż minie tyle czasu rzeczywistego, ile czasu filmu (bez czasu pauzy)."""
        if not self.realtime:
            return
        now = time.perf_counter()
        if self.t0 is None:
            self.t0, self.ts0 = now, timestamp_s
            return
        delay = (timestamp_s - self.ts0) - (now - self.t0 - paused_s)
        if delay > 0:
            time.sleep(delay)


class FrameSlot:
    """Jedno miejsce na najnowszą klatkę (nadpisywane – nigdy nie blokuje producenta)."""

    def __init__(self) -> None:
        self._frame: np.ndarray | None = None
        self._seq, self._read = 0, 0
        self._lock = threading.Lock()

    def put(self, frame: np.ndarray | None) -> None:
        if frame is not None:
            with self._lock:
                self._frame, self._seq = frame, self._seq + 1

    def take_new(self) -> np.ndarray | None:
        """Najnowsza klatka, jeśli jest nowa od ostatniego odczytu; inaczej None."""
        with self._lock:
            if self._seq == self._read:
                return None
            self._read = self._seq
            return self._frame


def opencv_gui_available() -> bool:
    try:
        cv2.namedWindow("__test__")
        cv2.destroyWindow("__test__")
        return True
    except cv2.error:
        return False


class CvViewer:
    """Okno OpenCV z obsługą klawiszy."""

    def __init__(self, title: str) -> None:
        self.title, self.closed, self.shown = title, False, False
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowTitle(WINDOW, title)

    def show(self, frame: np.ndarray) -> None:
        cv2.imshow(WINDOW, frame)
        self.shown = True

    def poll_key(self) -> str | None:
        key = cv2.waitKey(1) & 0xFF
        if self.shown and not self._visible():
            self.closed = True
        return {32: " ", ord("q"): "q", 27: "q"}.get(key)

    @staticmethod
    def _visible() -> bool:
        """Czy okno jest jeszcze otwarte (zamknięcie krzyżykiem = koniec). Backend Qt (Linux) rzuca
        błąd zamiast zwrócić wartość, gdy okno nie jest gotowe – wtedy uznajemy, że jest otwarte."""
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return True

    def close(self) -> None:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


class FfplayViewer:
    """Zapas bez GUI w OpenCV: klatki przez pipe do ffplay (q w oknie ffplay = wyjście)."""

    def __init__(self, title: str) -> None:
        self.title, self.proc, self.closed = title, None, False

    def show(self, frame: np.ndarray) -> None:
        if self.proc is None:
            h, w = frame.shape[:2]
            self.proc = subprocess.Popen(["ffplay", "-loglevel", "error", "-window_title", self.title,
                                          "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{w}x{h}",
                                          "-framerate", "60", "-fflags", "nobuffer", "-i", "-"],
                                         stdin=subprocess.PIPE)
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError):
            self.closed = True

    def poll_key(self) -> str | None:
        if self.proc is not None and self.proc.poll() is not None:
            self.closed = True
        time.sleep(0.005)
        return None

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.terminate()


def make_viewer(title: str) -> CvViewer | FfplayViewer:
    if opencv_gui_available():
        return CvViewer(title)
    if shutil.which("ffplay"):
        log.info("OpenCV bez GUI – podgląd przez ffplay (pauza niedostępna, q w oknie = wyjście)")
        return FfplayViewer(title)
    raise SystemExit("Brak okna podglądu: zainstaluj opencv-python (nie -headless) albo ffmpeg (ffplay)")


def run_with_viewer(work: Callable[[FrameSlot, RunControl], object], title: str) -> object:
    """Uruchamia `work` w wątku roboczym, a okno w głównym. Zwraca wynik `work`."""
    slot, control, result = FrameSlot(), RunControl(), {}
    worker = threading.Thread(target=lambda: result.setdefault("value", _safe(work, slot, control, result)),
                              name="pipeline", daemon=True)
    viewer = make_viewer(title)
    worker.start()
    try:
        while worker.is_alive() and not viewer.closed:
            frame = slot.take_new()
            if frame is not None:
                viewer.show(frame)
            key = viewer.poll_key()
            if key == " ":
                control.toggle_pause()
            elif key == "q":
                control.stop()
        control.stop()
        worker.join()
    finally:
        viewer.close()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _safe(work: Callable, slot: FrameSlot, control: RunControl, result: dict) -> object:
    try:
        return work(slot, control)
    except BaseException as exc:  # noqa: BLE001 – błąd przekazujemy do głównego wątku
        result["error"] = exc
        return None


def replay(run_dir: Path) -> None:
    """Plan B na demo: odtwarza annotated.mp4 z wcześniejszego przebiegu w tempie nagrania."""
    from src.config import load_config
    from src.pipeline.video_io import VideoReader

    video = run_dir / "annotated.mp4"
    if not video.exists():
        raise SystemExit(f"Brak {video} – przebieg bez zapisu wideo?")
    reader = VideoReader(video, load_config()["video"])

    def work(slot: FrameSlot, control: RunControl) -> None:
        pacer = Pacer("realtime")
        for _, timestamp_s, frame in reader:
            if not control.wait_if_paused():
                break
            pacer.wait(timestamp_s, control.paused_s)
            slot.put(frame)
        reader.close()

    run_with_viewer(work, f"replay: {run_dir.name}")
