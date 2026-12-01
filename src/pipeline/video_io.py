"""Odczyt filmu i wydajny zapis wyjścia.

Zapis: klatki idą rurą prosto do ffmpeg (H.264, yuv420p, faststart) – plik od razu
działa w przeglądarce. Gdy ffmpeg nie ma – fallback OpenCV (mp4v, bez podglądu w przeglądarce).
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int


class VideoReader:
    """Iteruje po klatkach: (frame_id, timestamp_s, frame). Czas = frame_id / FPS (czas filmu)."""

    def __init__(self, path: str | Path) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Nie ma pliku wideo: {path}")
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"OpenCV nie umie otworzyć {path} (uszkodzony plik lub kodek?)")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.info = VideoInfo(fps if fps and fps > 0 else 30.0,
                              int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                              int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_id = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield frame_id, frame_id / self.info.fps, frame
            frame_id += 1

    def close(self) -> None:
        self.cap.release()


class VideoWriter:
    """Zapis klatek BGR do MP4."""

    def __init__(self, path: Path, info: VideoInfo, output_cfg: dict[str, Any]) -> None:
        self.path = path
        self.proc: subprocess.Popen | None = None
        self.cv_writer: cv2.VideoWriter | None = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(self._ffmpeg_cmd(info, output_cfg), stdin=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        else:
            log.warning("Brak ffmpeg – zapis przez OpenCV (mp4v), wideo może nie działać w przeglądarce")
            self.cv_writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                                             (info.width, info.height))

    def _ffmpeg_cmd(self, info: VideoInfo, cfg: dict[str, Any]) -> list[str]:
        return ["ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
                "-r", f"{info.fps}", "-i", "-",
                "-c:v", cfg["video_codec"], "-preset", cfg["ffmpeg_preset"], "-crf", str(cfg["crf"]),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        else:
            self.cv_writer.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                log.error("ffmpeg zakończył się błędem – sprawdź %s", self.path)
        if self.cv_writer is not None:
            self.cv_writer.release()


class JsonlWriter:
    """Zapis linii JSONL z buforowaniem (rzadkie operacje na dysku)."""

    def __init__(self, path: Path, buffer_lines: int) -> None:
        self.file = path.open("w", encoding="utf-8")
        self.buffer: list[str] = []
        self.buffer_lines = buffer_lines

    def write(self, line: str) -> None:
        self.buffer.append(line)
        if len(self.buffer) >= self.buffer_lines:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.file.write("\n".join(self.buffer) + "\n")
            self.buffer.clear()

    def close(self) -> None:
        self.flush()
        self.file.close()
