"""Odczyt i zapis wideo + zapis JSONL.

Odczyt:
- dekodowanie w osobnym wątku (kolejka max `video.queue_size` klatek),
- sprzętowe (PyAV: VA-API / VideoToolbox), a gdy PyAV go nie ma – systemowy
  `ffmpeg -hwaccel` przez pipe; zawsze fallback do programowego,
- od razu skalowanie do rozdzielczości ROBOCZEJ (nigdy powiększanie), 10-bit -> 8-bit BGR,
  obrót z metadanych, czas z PTS (zmienny FPS).
Zapis: koder sprzętowy z listy w configu, fallback libx264; kodowanie w OSOBNYM wątku
(kolejka max `output.video_queue_size` klatek) – główna pętla tylko oddaje klatkę.
"""
from __future__ import annotations

import io
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import av
import cv2
import numpy as np

log = logging.getLogger(__name__)

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


@dataclass
class VideoInfo:
    fps: float
    width: int                # klatka ROBOCZA (to dostaje cały pipeline)
    height: int
    frame_count: int          # 0, gdy kontener nie podaje
    source_width: int         # oryginał po obrocie (w tym układzie jest JSONL)
    source_height: int
    backend: str = "sw"
    rotation: int = 0

    @property
    def scale(self) -> tuple[float, float]:
        """Mnożniki robocza -> oryginał (dla ramek w JSONL)."""
        return self.source_width / self.width, self.source_height / self.height


def work_size(width: int, height: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Rozmiar roboczy: zmniejszenie z zachowaniem proporcji, nigdy powiększenie; wymiary parzyste."""
    scale = min(1.0, max_w / width, max_h / height)
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def display_rotation(frame_or_stream_rotation: int | float | None) -> int:
    """Kąt obrotu zgodnie z ruchem wskazówek zegara (0/90/180/270) z metadanych PyAV."""
    return int(round(-(frame_or_stream_rotation or 0))) % 360


# ---------------------------------------------------------------------------
# Dekodery (zwracają (timestamp_s, klatka BGR w rozdzielczości roboczej))
# ---------------------------------------------------------------------------
class PyAvDecoder:
    """Dekodowanie PyAV (programowe lub sprzętowe przez HWAccel)."""

    def __init__(self, path: str, video_cfg: dict[str, Any], hw_device: str | None) -> None:
        kwargs = {}
        if hw_device:
            from av.codec.hwaccel import HWAccel
            kwargs["hwaccel"] = HWAccel(device_type=hw_device, allow_software_fallback=True)
        self.container = av.open(path, **kwargs)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.backend = f"pyav-{hw_device}" if hw_device else "pyav-sw"
        self.decoder = self.container.decode(self.stream)
        # Obrót jest tylko w metadanych klatki – podglądamy pierwszą (i potem ją oddajemy).
        start = time.perf_counter()
        self.first = next(self.decoder, None)
        self.decode_s, self.scale_s = time.perf_counter() - start, 0.0
        self.info = self._probe(video_cfg)

    def _probe(self, cfg: dict[str, Any]) -> VideoInfo:
        cc, rate = self.stream.codec_context, self.stream.average_rate or self.stream.guessed_rate
        rotation = display_rotation(self.first.rotation if self.first is not None else 0)
        src_w, src_h = (cc.height, cc.width) if rotation in (90, 270) else (cc.width, cc.height)
        w, h = work_size(src_w, src_h, cfg["work_width"], cfg["work_height"])
        return VideoInfo(float(rate) if rate else 30.0, w, h, self.stream.frames or 0, src_w, src_h,
                         self.backend, rotation)

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        fps, rotation = self.info.fps, self.info.rotation
        dec_w, dec_h = (self.info.height, self.info.width) if rotation in (90, 270) else (
            self.info.width, self.info.height)
        frame, index = self.first, 0
        while True:
            if index > 0:
                start = time.perf_counter()
                frame = next(self.decoder, None)
                self.decode_s += time.perf_counter() - start
            if frame is None:
                return
            start = time.perf_counter()
            # Jedno wywołanie swscale: skalowanie + konwersja koloru (także 10-bit -> 8-bit BGR).
            image = frame.reformat(dec_w, dec_h, format="bgr24", interpolation="AREA").to_ndarray()
            image = cv2.rotate(image, ROTATIONS[rotation]) if rotation else image
            self.scale_s += time.perf_counter() - start
            yield (float(frame.time) if frame.time is not None else index / fps), image
            index += 1

    def close(self) -> None:
        self.container.close()


class FfmpegPipeDecoder:
    """Zapas dla Linuksa: systemowy ffmpeg dekoduje i skaluje na GPU (VA-API), klatki BGR przez pipe.

    Czas = numer klatki / FPS (przez pipe nie ma PTS) – poprawny dla filmów o stałym FPS.
    """

    def __init__(self, path: str, video_cfg: dict[str, Any], hw_device: str) -> None:
        probe = PyAvDecoder(path, video_cfg, None)       # tylko metadane
        self.info, self.backend = probe.info, f"ffmpeg-{hw_device}"
        self.info.backend = self.backend
        probe.close()
        self.proc = subprocess.Popen(self._command(path, hw_device), stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=10 ** 7)
        self.decode_s = self.scale_s = 0.0

    def _command(self, path: str, hw_device: str) -> list[str]:
        w, h = self.info.width, self.info.height
        if hw_device == "vaapi":
            hw = ["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi"]
            vf = f"scale_vaapi=w={w}:h={h}:format=nv12,hwdownload,format=nv12"
        else:
            hw, vf = ["-hwaccel", hw_device], f"scale={w}:{h}:flags=area"
        return ["ffmpeg", "-v", "error", *hw, "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        size, index = self.info.width * self.info.height * 3, 0
        while True:
            start = time.perf_counter()
            data = self.proc.stdout.read(size)
            self.decode_s += time.perf_counter() - start
            if len(data) < size:
                return
            image = np.frombuffer(data, np.uint8).reshape(self.info.height, self.info.width, 3)
            yield index / self.info.fps, image
            index += 1

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()


def default_hw_device() -> str:
    if sys.platform == "darwin":
        return "videotoolbox"
    return "d3d11va" if sys.platform == "win32" else "vaapi"


def pipe_supports(device: str) -> bool:
    """Zapas przez systemowy ffmpeg zna tylko VA-API (Linux) i VideoToolbox (Mac).

    Na Windows `ffmpeg -hwaccel vaapi` nie działa i oddaje 0 klatek bez błędu.
    """
    return (device == "vaapi" and sys.platform.startswith("linux")) or \
        (device == "videotoolbox" and sys.platform == "darwin")


def open_decoder(path: str, video_cfg: dict[str, Any]) -> PyAvDecoder | FfmpegPipeDecoder:
    """Wybór backendu wg `video.decode`: auto / hw / sw. Zawsze kończy się czymś działającym."""
    mode = video_cfg["decode"]
    device = default_hw_device() if video_cfg["hw_device"] == "auto" else video_cfg["hw_device"]
    if mode != "sw":
        from av.codec.hwaccel import hwdevices_available
        if device in hwdevices_available():
            return PyAvDecoder(path, video_cfg, device)
        if video_cfg["ffmpeg_fallback"] and pipe_supports(device) and shutil.which("ffmpeg"):
            return FfmpegPipeDecoder(path, video_cfg, device)
        level = logging.WARNING if mode == "hw" else logging.INFO
        log.log(level, "Dekodowanie sprzętowe (%s) niedostępne – używam programowego", device)
    return PyAvDecoder(path, video_cfg, None)


# ---------------------------------------------------------------------------
# Czytnik z wątkiem dekodującym
# ---------------------------------------------------------------------------
_END = object()


class VideoReader:
    """Iteruje po klatkach roboczych: (frame_id, timestamp_s, klatka BGR). Dekodowanie w tle."""

    def __init__(self, path: str | Path, video_cfg: dict[str, Any]) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Nie ma pliku wideo: {path}")
        try:
            self.decoder = open_decoder(str(path), video_cfg)
        except av.error.FFmpegError as exc:
            raise ValueError(f"Nie umiem otworzyć {path}: {exc}") from exc
        self.info = self.decoder.info
        self.queue: queue.Queue = queue.Queue(maxsize=video_cfg["queue_size"])
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._produce, name="decoder", daemon=True)
        log.info("Wideo %s: %dx%d -> robocza %dx%d, %.2f FPS, dekoder %s%s", Path(path).name,
                 self.info.source_width, self.info.source_height, self.info.width, self.info.height,
                 self.info.fps, self.info.backend, f", obrót {self.info.rotation}°" if self.info.rotation else "")

    def _produce(self) -> None:
        """Wątek: dekoduje i wkłada klatki do kolejki (blokuje się, gdy pipeline nie nadąża)."""
        try:
            for item in self.decoder.frames():
                if self.stop.is_set():
                    break
                self.queue.put(item)
        except Exception as exc:  # noqa: BLE001 – przekazujemy błąd do głównego wątku
            self.queue.put(exc)
        self.queue.put(_END)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if not self.thread.is_alive():
            self.thread.start()
        frame_id = 0
        while (item := self.queue.get()) is not _END:
            if isinstance(item, Exception):
                raise item
            yield frame_id, item[0], item[1]
            frame_id += 1

    def timing_s(self) -> dict[str, float]:
        return {"0a_dekodowanie": self.decoder.decode_s, "0b_skalowanie": self.decoder.scale_s}

    def close(self) -> None:
        self.stop.set()
        while self.thread.is_alive():          # odblokuj wątek czekający na miejsce w kolejce
            try:
                self.queue.get_nowait()
            except queue.Empty:
                time.sleep(0.001)
        self.decoder.close()


def probe_video(path: str | Path, video_cfg: dict[str, Any]) -> VideoInfo:
    """Parametry filmu (oryginał i rozdzielczość robocza) bez dekodowania klatek."""
    decoder = PyAvDecoder(str(path), video_cfg, None)
    decoder.close()
    return decoder.info


# ---------------------------------------------------------------------------
# Zapis
# ---------------------------------------------------------------------------
def _codec_works(codec: str, fps: float, width: int, height: int, cfg: dict[str, Any]) -> bool:
    """Próbne zakodowanie czarnej klatki w pamięci – czy koder działa na tej maszynie."""
    if codec not in av.codecs_available:
        return False
    try:
        with av.open(io.BytesIO(), mode="w", format="mp4") as container:
            stream = _add_stream(container, codec, fps, width, height, cfg)
            frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), np.uint8), format="bgr24")
            container.mux(stream.encode(frame))
            container.mux(stream.encode(None))
        return True
    except (av.error.FFmpegError, ValueError):
        return False


def _add_stream(container: Any, codec: str, fps: float, width: int, height: int, cfg: dict[str, Any]) -> Any:
    stream = container.add_stream(codec, rate=Fraction(fps).limit_denominator(1001))
    stream.width, stream.height = width, height
    if codec == "libx264":
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": cfg["video_preset"], "crf": str(cfg["crf"])}
    else:
        stream.pix_fmt = "nv12"
        stream.bit_rate = cfg["hw_bitrate"]
    return stream


class VideoWriter:
    """Zapis klatek BGR do MP4 (H.264): pierwszy działający koder z `output.video_codecs`.

    write() tylko wkłada klatkę do kolejki; konwersję kolorów i kodowanie robi wątek w tle
    (pkt 11 specyfikacji: dekodowanie, przetwarzanie i zapis w osobnych wątkach). Pełna kolejka
    = pętla czeka (żadna klatka nie ginie). Klatki NIE wolno potem modyfikować (OutputWriter
    oddaje własną kopię z adnotacjami).
    """

    def __init__(self, path: Path, fps: float, width: int, height: int, output_cfg: dict[str, Any]) -> None:
        width, height = width - width % 2, height - height % 2
        codec = next((c for c in output_cfg["video_codecs"] if _codec_works(c, fps, width, height, output_cfg)),
                     None)
        if codec is None:
            raise RuntimeError(f"Żaden koder z output.video_codecs nie działa: {output_cfg['video_codecs']}")
        self.path, self.fps, self.cfg, self.frames = path, fps, output_cfg, 0
        self._open(codec, width, height)
        self.encode_s = 0.0                           # czas pracy wątku kodera
        self.queue: queue.Queue = queue.Queue(maxsize=output_cfg["video_queue_size"])
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._encode_loop, name="video-writer", daemon=True)
        self.thread.start()
        log.info("Koder wideo wyjściowego: %s (%dx%d, w osobnym wątku)", codec, width, height)

    def _open(self, codec: str, width: int, height: int) -> None:
        self.container = av.open(str(self.path), mode="w", options={"movflags": "+faststart"})
        self.stream = _add_stream(self.container, codec, self.fps, width, height, self.cfg)
        self.codec = codec

    def _encode(self, frame: np.ndarray) -> None:
        """Koduje klatkę. Gdy koder sprzętowy odmówi już na pierwszej klatce (VideoToolbox potrafi
        przejść próbę, a w długo działającym procesie, np. frontendzie, odmówić przy drugim filmie),
        zapis przełącza się na libx264 – analiza nie przerywa się z powodu samego wideo."""
        try:
            self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
        except av.error.FFmpegError as exc:
            if self.frames or self.codec == "libx264" or "libx264" not in av.codecs_available:
                raise
            log.warning("Koder %s odmówił (%s) – zapis wideo przez libx264", self.codec, exc)
            try:
                self.container.close()
            except av.error.FFmpegError:
                pass
            self._open("libx264", self.stream.width, self.stream.height)
            self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
        self.frames += 1

    def write(self, frame: np.ndarray) -> None:
        """Oddaje klatkę do zakodowania (czeka tylko, gdy kolejka jest pełna)."""
        self._raise_if_failed()
        self.queue.put(frame)

    def close(self) -> None:
        """Koduje resztę kolejki, opróżnia koder i zamyka plik."""
        self.queue.put(None)
        self.thread.join()
        self._raise_if_failed()

    def _encode_loop(self) -> None:
        """Wątek kodera: klatki z kolejki -> H.264 -> MP4; None = koniec."""
        finished = False                                   # czy odebrano już znacznik końca (None)
        try:
            while (frame := self.queue.get()) is not None:
                start = time.perf_counter()
                frame = frame[: self.stream.height, : self.stream.width]
                self._encode(frame)
                self.encode_s += time.perf_counter() - start
            finished = True
            self.container.mux(self.stream.encode(None))   # opróżnienie bufora kodera
        except BaseException as exc:                       # noqa: BLE001 – zgłaszamy w wątku głównym
            self.error = exc
            if not finished:
                self._drain()
        finally:
            self.container.close()

    def _drain(self) -> None:
        """Po błędzie odbiera resztę kolejki, żeby write()/close() się nie zablokowały."""
        while self.queue.get() is not None:
            pass

    def _raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Błąd kodowania wideo ({self.codec}): {self.error}") from self.error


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
