"""Pre-AI – deterministyczna kaskada wykrywania kogutów (PyAV + OpenCV + NumPy, zero ML).

Dwa sposoby użycia:
* w pipeline zespołu: adapter `PreAIBeaconSource` (src/interface/pre_ai_source.py) woła
  `PreAIPipeline.process()` dla każdej klatki roboczej – podpięty przez `beacon.source` w config.yaml,
* samodzielnie: `PreAISession` dekoduje film w wątku w tle i oddaje `CandidatePacket` z RAM.

Kaskada: Etap 1 (FastPixelGate + SceneAnalyzer) → Etap 2 (LightBlobTracker) → Etap 3 (zdarzenia, ROI).
Parametry: sekcja `beacon_a.pre_ai` w config.yaml (PreAIConfig). Moduł nie zapisuje nic na dysk.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import av
import cv2
import numpy as np

from .contracts import GRID_COLS, GRID_ROWS, CandidatePacket, LightTrack, RealtimePeakBuffer
from .gate import FastPixelGate
from .pre_ai_config import DAY, DUSK, NIGHT, PreAIConfig, load_pre_ai_config
from .roi import EventAggregator, compute_ai_roi
from .scene import SceneAnalyzer
from .tracker import LightBlobTracker
from .white_flash import WhiteFlashMap

__all__ = ["PreAISession", "PreAIConfig", "PipelineStats", "PreAIPipeline", "CandidatePacket",
           "LightTrack", "GRID_ROWS", "GRID_COLS", "load_pre_ai_config", "pre_ai_worker"]

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineStats:
    """Liczniki i czasy etapów (do podsumowań run_standalone)."""

    native_w: int = 0
    native_h: int = 0
    proc_w: int = 0
    proc_h: int = 0
    fps: float = 0.0
    scaled: bool = False
    history_offset: int = 0
    hold_frames: int = 0
    frames: int = 0
    stage1_rejected: int = 0
    stage2_frames: int = 0
    packets: int = 0
    events: int = 0
    decode_s: float = 0.0
    convert_s: float = 0.0
    stage1_s: float = 0.0
    stage2_s: float = 0.0
    stage3_s: float = 0.0
    wall_s: float = 0.0
    light_mode_frames: dict = field(default_factory=lambda: {NIGHT: 0, DUSK: 0, DAY: 0})
    mean_luma_sum: float = 0.0
    ego_abs_sum: float = 0.0
    finished: bool = False
    error: str | None = None


class PreAIPipeline:
    """Kaskada dla jednego filmu o stałym rozmiarze klatki."""

    def __init__(self, native_w: int, native_h: int, fps: float, cfg: PreAIConfig,
                 stats: PipelineStats | None = None) -> None:
        self.cfg, self.stats, self.fps = cfg, stats or PipelineStats(), fps
        self.native_w, self.native_h = native_w, native_h
        self._init_sizes()
        roi_h, roi_w = self.y1 - self.y0, self.proc_w
        hist_off = max(1, int(round(cfg.history_offset_base * fps / cfg.base_fps)))
        hold = max(1, int(round(cfg.hold_seconds * fps)))
        min_px = max(cfg.gate_min_px_abs, int(cfg.gate_min_px_frac * roi_h * roi_w))
        self.gate = FastPixelGate(roi_h, roi_w, hist_off, hold, cfg.gate_jump_thr, cfg.gate_v_min, min_px)
        self.white = WhiteFlashMap(roi_h, roi_w, cfg) if cfg.white_enabled else None   # [white-flash]
        self.scene = SceneAnalyzer(roi_h, roi_w, cfg)
        self.tracker = LightBlobTracker(roi_h, roi_w, self.y0, self.proc_w, self.proc_h, fps, cfg)
        self.events = EventAggregator(cfg.prob_threshold, max(1, int(round(cfg.event_gap_s * fps))))
        self.last_ego = (0.0, 0.0)
        self.last_stage1_ms = self.last_stage2_ms = 0.0
        st = self.stats
        st.native_w, st.native_h, st.proc_w, st.proc_h = native_w, native_h, self.proc_w, self.proc_h
        st.fps, st.scaled, st.history_offset, st.hold_frames = fps, self.scaled, hist_off, hold

    def _init_sizes(self) -> None:
        """Rozdzielczość robocza: wąskie filmy bez skalowania, szersze → proc_width (proporcje)."""
        cfg = self.cfg
        self.scaled = self.native_w > cfg.max_native_width_no_scale
        if self.scaled:
            self.proc_w = cfg.proc_width
            self.proc_h = int(self.native_h * cfg.proc_width / self.native_w)
            self.proc_h -= self.proc_h % 2                     # swscale woli parzyste wymiary
        else:
            self.proc_w, self.proc_h = self.native_w, self.native_h
        self.y0, self.y1 = int(round(cfg.roi_y0 * self.proc_h)), int(round(cfg.roi_y1 * self.proc_h))
        self._proc_buf = np.empty((self.proc_h, self.proc_w, 3), np.uint8) if self.scaled else None
        self._reformat_kw = {"width": self.proc_w, "height": self.proc_h, "format": "bgr24",
                             "interpolation": cfg.interpolation}

    # ------------------------------------------------------------ klatka BGR
    def process_bgr(self, frame_bgr: np.ndarray, frame_idx: int) -> float | None:
        """Etapy 1–2 dla gotowej klatki BGR (np. z pętli zespołu). None = odrzucona bramką.

        Klatka nie jest modyfikowana; szersze klatki są zmniejszane do bufora roboczego.
        """
        if frame_bgr.shape[:2] != (self.native_h, self.native_w):
            raise ValueError(f"klatka {frame_bgr.shape[1]}x{frame_bgr.shape[0]} ≠ "
                             f"{self.native_w}x{self.native_h} z konstruktora")
        t0 = time.perf_counter()
        proc = frame_bgr
        if self._proc_buf is not None:
            proc = cv2.resize(frame_bgr, (self.proc_w, self.proc_h), dst=self._proc_buf,
                              interpolation=cv2.INTER_AREA)
        self.stats.convert_s += time.perf_counter() - t0
        self.stats.frames += 1
        return self._stages_1_2(proc, frame_idx)

    def _stages_1_2(self, proc: np.ndarray, frame_idx: int) -> float | None:
        """Bramka + scena (Etap 1), tracker z ego-motion (Etap 2)."""
        st, t1 = self.stats, time.perf_counter()
        roi = proc[self.y0:self.y1]                        # widok, bez kopii
        # [white-flash] mapa białych błysków uczy się tła stale, ale liczy się tylko w trybach z white_modes:
        # w nocy białe błyski to prawie zawsze reflektory (kogut w nocy zachowuje kolor)
        white_px = self.white.update(roi) if self.white is not None else 0
        use_white = self.white is not None and self.scene.mode in self.cfg.white_modes
        white_hit = use_white and white_px >= self.cfg.white_gate_min_px
        active = self.gate.step(roi, white_hit)          # [white-flash] białe błyski też otwierają bramkę
        self.scene.observe(roi)
        st.light_mode_frames[self.scene.mode] += 1
        st.mean_luma_sum += self.scene.mean_luma
        t2 = time.perf_counter()
        st.stage1_s += t2 - t1
        self.last_stage1_ms, self.last_stage2_ms = (t2 - t1) * 1e3, 0.0
        if not active:
            st.stage1_rejected += 1
            return None
        self.last_ego = self.scene.ego_shift() if self.cfg.ego_motion else (0.0, 0.0)
        st.ego_abs_sum += abs(complex(*self.last_ego))
        prob = self.tracker.update(roi, frame_idx, *self.last_ego, self.scene.mode,
                                   self.white.mask if use_white else None)
        self.last_stage2_ms = (time.perf_counter() - t2) * 1e3
        st.stage2_s += self.last_stage2_ms / 1e3
        st.stage2_frames += 1
        return prob

    # ------------------------------------------------------------ klatka PyAV
    def process(self, frame: av.VideoFrame, frame_idx: int) -> CandidatePacket | None:
        """Pełna kaskada dla klatki PyAV (ścieżka PreAISession); pakiet albo None."""
        t0 = time.perf_counter()
        proc = self._decode_proc(frame)
        self.stats.convert_s += time.perf_counter() - t0
        self.stats.frames += 1
        prob = self._stages_1_2(proc, frame_idx)
        if prob is None:
            return None
        t3 = time.perf_counter()
        event_id = self.events.update(frame_idx, prob)
        pkt = None
        if prob >= self.cfg.prob_threshold:
            native = proc if not self.scaled else frame.to_ndarray(format="bgr24")   # pełna klatka tylko tu
            pts = frame.time if frame.time is not None else frame_idx / self.fps
            pkt = self.make_packet(native, frame_idx, float(pts), prob, event_id)
        self.stats.stage3_s += time.perf_counter() - t3
        return pkt

    def _decode_proc(self, frame: av.VideoFrame) -> np.ndarray:
        """Klatka robocza; skalowanie w C (swscale), gdy film jest szeroki."""
        if not self.scaled:
            return frame.to_ndarray(format="bgr24")
        try:
            return frame.reformat(**self._reformat_kw).to_ndarray()
        except (TypeError, ValueError):                      # starsze PyAV bez interpolation=str
            self._reformat_kw.pop("interpolation", None)
            return frame.reformat(**self._reformat_kw).to_ndarray()

    def make_packet(self, native: np.ndarray, frame_idx: int, pts: float, prob: float,
                    event_id: int) -> CandidatePacket:
        """CandidatePacket dla bieżącego stanu trackera."""
        cfg, tr, sc = self.cfg, self.tracker, self.scene
        tracks = tr.snapshot_tracks(cfg.snapshot_min_prob)
        roi_norm, roi_px = compute_ai_roi(tracks, self.native_w, self.native_h, cfg)
        self.stats.packets += 1
        self.stats.events = self.events.event_id
        return CandidatePacket(
            frame_idx=frame_idx, pts_sec=pts, frame_bgr=native, frame_probability=prob,
            emergency_score=tr.p_emergency, amber_score=tr.p_amber, active_event_id=event_id,
            recommended_roi_norm=roi_norm, roi_px=roi_px, tracks=tracks,
            spatial_prob_grid=tr.spatial_prob_grid.copy(), mean_luma=sc.mean_luma, light_mode=sc.mode,
            ego_dx=self.last_ego[0], ego_dy=self.last_ego[1],
            stage1_ms=self.last_stage1_ms, stage2_ms=self.last_stage2_ms)


# =========================================================================== #
#  Wątek producenta (PreAISession)
# =========================================================================== #
def pre_ai_worker(video_path: str, out_buffer: RealtimePeakBuffer, stats: PipelineStats,
                  stop_event: threading.Event, cfg: PreAIConfig, realtime: bool = False,
                  on_packet: Callable[[CandidatePacket], None] | None = None) -> None:
    """Dekoduje film i zasila RealtimePeakBuffer. Wyjątek trafia do `stats.error`."""
    t_start = time.perf_counter()
    try:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            rate = float(stream.average_rate or stream.guessed_rate or 0) or cfg.base_fps
            pipeline = PreAIPipeline(stream.width or stream.codec_context.width,
                                     stream.height or stream.codec_context.height, rate, cfg, stats)
            _decode_loop(container.decode(stream), pipeline, out_buffer, stop_event, realtime,
                         on_packet, t_start)
    except Exception as exc:  # noqa: BLE001 — przekazujemy do sesji
        stats.error = f"{type(exc).__name__}: {exc}"
        log.exception("Pre-AI: błąd producenta")
    finally:
        stats.wall_s = time.perf_counter() - t_start
        stats.finished = True
        out_buffer.close()


def _decode_loop(frames: Iterator[av.VideoFrame], pipeline: PreAIPipeline, out_buffer: RealtimePeakBuffer,
                 stop_event: threading.Event, realtime: bool,
                 on_packet: Callable[[CandidatePacket], None] | None, t_start: float) -> None:
    """Pętla klatek: (opcjonalnie) tempo nagrania, kaskada, push do bufora."""
    idx = 0
    while not stop_event.is_set():
        td = time.perf_counter()
        frame = next(frames, None)
        pipeline.stats.decode_s += time.perf_counter() - td
        if frame is None:
            break
        if realtime and frame.time is not None:
            time.sleep(max(0.0, frame.time - (time.perf_counter() - t_start)))
        pkt = pipeline.process(frame, idx)
        if pkt is not None:
            if on_packet is not None:
                on_packet(pkt)                         # hook w RAM (np. rejestr zdarzeń)
            out_buffer.push(pkt)                       # nigdy nie blokuje
        idx += 1


# =========================================================================== #
#  PUBLICZNE API – PreAISession
# =========================================================================== #
class PreAISession:
    """Pre-AI w wątku w tle; pakiety z RAM przez `for packet in session` albo `get_next_packet()`.

        with PreAISession("film.mp4") as session:          # config z config.yaml
            for packet in session:
                crop = packet.get_roi_crop()
    """

    def __init__(self, source: str, config: PreAIConfig | None = None, *, buffer_size: int | None = None,
                 realtime: bool = False, on_packet: Callable[[CandidatePacket], None] | None = None,
                 profile: str | None = None) -> None:
        self.source, self.realtime, self._on_packet = source, realtime, on_packet
        self.config = config or load_pre_ai_config(profile=profile)       # profile np. "cctv"
        self.stats = PipelineStats()
        self._buffer = RealtimePeakBuffer(buffer_size or self.config.buffer_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> PreAISession:
        """Uruchamia wątek producenta (idempotentne)."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=pre_ai_worker, name="pre-ai-producer", daemon=True,
                args=(self.source, self._buffer, self.stats, self._stop, self.config, self.realtime,
                      self._on_packet))
            self._thread.start()
        return self

    def stop(self, timeout: float | None = None) -> None:
        """Zatrzymuje producenta i zamyka bufor."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout if timeout is not None else self.config.stop_timeout_s)
        self._buffer.close()

    def __enter__(self) -> PreAISession:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def get_next_packet(self, timeout: float | None = None) -> CandidatePacket | None:
        """Najlepszy świeży pakiet albo None (timeout / koniec – sprawdź `finished`)."""
        if self._thread is None:
            raise RuntimeError("PreAISession nie jest uruchomiona (użyj `with` albo start())")
        return self._buffer.pop_best_latest(self.config.poll_timeout_s if timeout is None else timeout)

    @property
    def finished(self) -> bool:
        """True, gdy producent skończył i bufor jest pusty."""
        return self._buffer.is_drained()

    def __iter__(self) -> Iterator[CandidatePacket]:
        while True:
            pkt = self.get_next_packet()
            if pkt is not None:
                yield pkt
            elif self.finished:
                break
        if self.stats.error:
            raise RuntimeError(f"Pre-AI producer failed: {self.stats.error}")

    @property
    def buffer_stats(self) -> dict[str, int]:
        b = self._buffer
        return {"pushed": b.pushed, "overwritten": b.overwritten, "discarded": b.discarded, "popped": b.popped}
