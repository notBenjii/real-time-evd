"""Odczyt i zapis wideo przez PyAV (jedno dekodowanie, bez zewnętrznego ffmpeg) + zapis JSONL.

Odczyt: klatki BGR uint8 w pełnej rozdzielczości, czas z pts strumienia (poprawny także
dla filmów o zmiennym FPS). Zapis: H.264 yuv420p + faststart – działa w przeglądarce.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import av
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int          # 0, gdy kontener nie podaje liczby klatek


def probe_video(path: str | Path) -> VideoInfo:
    """Parametry filmu bez dekodowania klatek."""
    with av.open(str(path)) as container:
        return _stream_info(container.streams.video[0])


def _stream_info(stream: av.video.stream.VideoStream) -> VideoInfo:
    rate = stream.average_rate or stream.guessed_rate
    fps = float(rate) if rate else 30.0
    return VideoInfo(fps, stream.codec_context.width, stream.codec_context.height, stream.frames or 0)


class VideoReader:
    """Iteruje po klatkach: (frame_id, timestamp_s, klatka BGR)."""

    def __init__(self, path: str | Path) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Nie ma pliku wideo: {path}")
        try:
            self.container = av.open(str(path))
        except av.error.FFmpegError as exc:
            raise ValueError(f"PyAV nie umie otworzyć {path}: {exc}") from exc
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"          # dekodowanie wielowątkowe
        self.info = _stream_info(self.stream)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        for frame_id, frame in enumerate(self.container.decode(self.stream)):
            timestamp_s = float(frame.time) if frame.time is not None else frame_id / self.info.fps
            yield frame_id, timestamp_s, frame.to_ndarray(format="bgr24")

    def close(self) -> None:
        self.container.close()


class VideoWriter:
    """Zapis klatek BGR do MP4 (H.264) przez PyAV."""

    def __init__(self, path: Path, fps: float, width: int, height: int, output_cfg: dict[str, Any]) -> None:
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream(output_cfg["video_codec"],
                                                rate=Fraction(fps).limit_denominator(1001))
        self.stream.width, self.stream.height = width - width % 2, height - height % 2   # yuv420p: parzyste
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": output_cfg["video_preset"], "crf": str(output_cfg["crf"])}

    def write(self, frame: np.ndarray) -> None:
        frame = frame[: self.stream.height, : self.stream.width]
        video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        self.container.mux(self.stream.encode(video_frame))

    def close(self) -> None:
        self.container.mux(self.stream.encode(None))   # opróżnienie bufora kodera
        self.container.close()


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
