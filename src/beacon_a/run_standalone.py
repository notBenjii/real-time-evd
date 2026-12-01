"""Test SAMEGO Pre-AI (zero AI/ML): tabela zdarzeń, statystyki etapów, opcjonalnie klatki JPG.

    python -m src.beacon_a.run_standalone videos/film.mp4
    python -m src.beacon_a.run_standalone videos/film.mp4 --save-debug outputs/pre_ai_debug
    python -m src.beacon_a.run_standalone videos/film.mp4 --save-debug outputs/pre_ai_debug --debug-mode all
    python -m src.beacon_a.run_standalone videos/film.mp4 --save-video outputs/pre_ai_debug.mp4

Parametry: config.yaml (beacon_a.pre_ai, beacon_a.debug). Pliki zapisuje WYŁĄCZNIE ten skrypt.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import queue
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src.config import DEFAULT_CONFIG_PATH, load_config

from .contracts import CandidatePacket
from .debug_view import DebugFrameWriter, write_debug_video
from .pre_ai_config import PreAIConfig, active_profile, log_loaded_config
from .pre_ai_pipeline import PipelineStats, PreAISession

log = logging.getLogger(__name__)


@dataclass(slots=True)
class EventRecord:
    """Podsumowanie jednego zdarzenia (active_event_id) zbierane w RAM."""

    event_id: int
    start_frame: int
    end_frame: int
    packets: int = 0
    peak_frame: int = -1
    peak_prob: float = -1.0
    color_score: dict = field(default_factory=dict)
    hz_samples: list = field(default_factory=list)
    snr_samples: list = field(default_factory=list)
    paired: bool = False
    reflections: int = 0
    modes: dict = field(default_factory=dict)
    peak_file: str = ""

    def add(self, pkt: CandidatePacket) -> None:
        self.end_frame, self.packets = pkt.frame_idx, self.packets + 1
        if pkt.frame_probability > self.peak_prob:
            self.peak_prob, self.peak_frame = pkt.frame_probability, pkt.frame_idx
        self.modes[pkt.light_mode] = self.modes.get(pkt.light_mode, 0) + 1
        lights = [t for t in pkt.tracks if not t.is_reflection]
        self.reflections += len(pkt.tracks) - len(lights)
        for t in lights:
            self.color_score[t.color] = self.color_score.get(t.color, 0.0) + t.track_prob
            self.paired |= t.is_paired_lightbar
        top = max(lights, key=lambda t: t.track_prob, default=None)
        if top is not None and top.hz > 0:
            self.hz_samples.append((top.color, top.hz))
            self.snr_samples.append(top.spectral_snr)

    @property
    def dominant_color(self) -> str:
        return max(self.color_score, key=self.color_score.__getitem__) if self.color_score else "-"

    @property
    def hz_estimate(self) -> float:
        vals = [hz for c, hz in self.hz_samples if c == self.dominant_color]
        return statistics.median(vals) if vals else 0.0

    @property
    def snr_estimate(self) -> float:
        return statistics.median(self.snr_samples) if self.snr_samples else 0.0

    @property
    def dominant_mode(self) -> str:
        return max(self.modes, key=self.modes.__getitem__) if self.modes else "-"


class PacketRecorder:
    """Callback `on_packet`: rejestr zdarzeń + opcjonalny bezstratny tap do zapisu JPG."""

    def __init__(self, tap: queue.Queue | None) -> None:
        self.events: dict[int, EventRecord] = {}
        self.tap = tap

    def __call__(self, pkt: CandidatePacket) -> None:
        eid = pkt.active_event_id
        self.events.setdefault(eid, EventRecord(eid, pkt.frame_idx, pkt.frame_idx)).add(pkt)
        if self.tap is not None:
            self.tap.put(pkt)          # tryb oceny: producent poczeka na zapis zamiast gubić klatki

    def set_peak_file(self, event_id: int, name: str) -> None:
        if event_id in self.events:
            self.events[event_id].peak_file = name


# =========================================================================== #
#  Uruchomienie
# =========================================================================== #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pre-AI – test samodzielny, zero AI")
    ap.add_argument("video")
    ap.add_argument("--config", default=None, help="ścieżka do config.yaml (domyślnie repo)")
    ap.add_argument("--prob-threshold", type=float, default=None, help="nadpisuje output.prob_threshold")
    ap.add_argument("--profile", default=None,
                    help="profil z beacon_a.profiles (np. cctv); 'none' = bez profilu; domyślnie beacon_a.profile")
    ego = ap.add_mutually_exclusive_group()
    ego.add_argument("--ego-motion", dest="ego_motion", action="store_true", default=None,
                     help="włącza kompensację ruchu kamery (dashcam)")
    ego.add_argument("--no-ego-motion", dest="ego_motion", action="store_false",
                     help="wyłącza kompensację ruchu kamery (statyczna kamera)")
    ap.add_argument("--realtime", action="store_true", help="dekoduj w tempie nagrania")
    ap.add_argument("--save-debug", metavar="FOLDER", default=None, help="zapisuj klatki .jpg z wizualizacją")
    ap.add_argument("--debug-mode", choices=("peaks", "all"), default="peaks")
    ap.add_argument("--save-video", metavar="PLIK.mp4", default=None,
                    help="[debug-video] film z wizualizacją każdej klatki (drugie przejście po filmie)")
    ap.add_argument("--verbose", action="store_true", help="loguj każdy odebrany pakiet")
    return ap.parse_args()


def _pre_ai_config(config: dict[str, Any], args: argparse.Namespace) -> PreAIConfig:
    """PreAIConfig z config.yaml (+ profil) z nadpisaniami z linii poleceń."""
    cfg = PreAIConfig.from_config(config, args.profile)
    changes: dict[str, Any] = {}
    if args.prob_threshold is not None:
        changes["prob_threshold"] = args.prob_threshold
    if args.ego_motion is not None:
        changes["ego_motion"] = args.ego_motion
    return dataclasses.replace(cfg, **changes) if changes else cfg


def _start_writer(args: argparse.Namespace, debug: dict[str, Any], cfg: PreAIConfig,
                  recorder: PacketRecorder) -> tuple[threading.Thread | None, DebugFrameWriter | None]:
    """Wątek zapisu JPG (tylko z --save-debug); podpina tap do rejestratora."""
    if not args.save_debug:
        return None, None
    removed = DebugFrameWriter.prepare_dir(args.save_debug)
    log.info("[debug] zapis do '%s' (tryb %s), usunięto %d starych plików", args.save_debug,
             args.debug_mode, removed)
    recorder.tap = queue.Queue(maxsize=debug["queue_size"])
    writer = DebugFrameWriter(args.save_debug, args.debug_mode, debug, (cfg.roi_y0, cfg.roi_y1),
                              on_peak=recorder.set_peak_file)
    th = threading.Thread(target=writer.run, args=(recorder.tap,), name="debug-writer", daemon=True)
    th.start()
    return th, writer


def _consume(session: PreAISession, verbose: bool) -> int:
    """Odbiera pakiety dokładnie tak, jak zrobi to skrypt zespołu."""
    received = 0
    for pkt in session:
        received += 1
        if verbose:
            color, hz = pkt.dominant_color()
            log.info("[evt %3d] f=%6d t=%7.2fs P=%.2f %s@%.1fHz %s roi=%s", pkt.active_event_id,
                     pkt.frame_idx, pkt.pts_sec, pkt.frame_probability, color, hz, pkt.light_mode, pkt.roi_px)
    return received


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    config = load_config(args.config)
    cfg = _pre_ai_config(config, args)
    profile = active_profile(config, args.profile) or "domyślny"
    log_loaded_config(cfg, f"{args.config or DEFAULT_CONFIG_PATH} (profil: {profile})")
    recorder = PacketRecorder(None)
    writer_th, writer = _start_writer(args, config["beacon_a"]["debug"], cfg, recorder)
    t0, received = time.perf_counter(), 0
    session = PreAISession(args.video, cfg, realtime=args.realtime, on_packet=recorder)
    try:
        with session:
            received = _consume(session, args.verbose)
    except KeyboardInterrupt:
        log.warning("[run] przerwano")
    except RuntimeError as exc:
        log.error("[run] %s", exc)
    finally:
        if writer_th is not None:
            recorder.tap.put(None)
            writer_th.join()
    log_summary(session.stats, session.buffer_stats, received, time.perf_counter() - t0,
                writer)
    log_event_table(recorder.events, session.stats.fps or cfg.base_fps, args.save_debug)
    if args.save_video:
        _save_video(args, cfg, config["beacon_a"]["debug"])


def _save_video(args: argparse.Namespace, cfg: PreAIConfig, debug: dict[str, Any]) -> None:
    """[debug-video] Film debug – osobne przejście, nie wpływa na statystyki powyżej."""
    t0 = time.perf_counter()
    n = write_debug_video(args.video, args.save_video, cfg, debug)
    log.info("[debug-video] zapisano %s (%d klatek, %.1f s)", args.save_video, n, time.perf_counter() - t0)


# =========================================================================== #
#  Raporty
# =========================================================================== #
def _ms(total_s: float, n: int) -> float:
    return total_s / max(1, n) * 1e3


def log_summary(p: PipelineStats, buf: dict[str, int], received: int, total_s: float,
                writer: DebugFrameWriter | None) -> None:
    """Statystyki wydajności i pracy etapów."""
    f = max(1, p.frames)
    modes = ", ".join(f"{k} {100.0 * v / f:.0f}%" for k, v in p.light_mode_frames.items() if v)
    lines = [
        "=" * 78, "PODSUMOWANIE PRE-AI", "=" * 78,
        f"  Wideo natywne / robocze  : {p.native_w}x{p.native_h} → {p.proc_w}x{p.proc_h} "
        f"({'skalowanie w C' if p.scaled else 'bez skalowania'}), {p.fps:.2f} FPS",
        f"  history_offset / hold    : {p.history_offset} / {p.hold_frames} klatek",
        f"  Klatki                   : {p.frames}",
        f"  FPS Pre-AI / łączny      : {p.frames / max(p.wall_s, 1e-9):.1f} / {p.frames / max(total_s, 1e-9):.1f}",
        f"  Śr. dekod+konwersja      : {_ms(p.decode_s + p.convert_s, p.frames):.3f} ms/klatkę",
        f"  Śr. Etap 1 / Etap 2      : {_ms(p.stage1_s, p.frames):.3f} / {_ms(p.stage2_s, p.stage2_frames):.3f} ms",
        f"  Odrzucone na Etapie 1    : {100.0 * p.stage1_rejected / f:.1f} %",
        f"  Oświetlenie              : {modes} (śr. luma {p.mean_luma_sum / f:.0f})",
        f"  Śr. |ego-motion|         : {p.ego_abs_sum / max(1, p.stage2_frames):.2f} px/klatkę",
        f"  Pakiety / zdarzenia      : {p.packets} / {p.events}",
        f"  Bufor                    : nadpisane {buf['overwritten']}, odrzucone przy pop {buf['discarded']}, "
        f"pobrane {buf['popped']} (odebrane {received})",
    ]
    if p.error:
        lines.insert(3, f"  BŁĄD producenta          : {p.error}")
    if writer is not None:
        lines.append(f"  Debug JPG                : {writer.saved} plików, {_ms(writer.busy_s, writer.saved):.1f} ms/plik"
                     " (producent czeka na zapis – FPS niemiarodajny)")
    for line in lines:
        log.info(line)


def log_event_table(events: dict[int, EventRecord], fps: float, debug_dir: str | None) -> None:
    """Tabela zdarzeń do porównania false positive'ów z prawdziwymi pojazdami."""
    log.info("ZDARZENIA (event_id)")
    if not events:
        log.info("  brak – żadna klatka nie przekroczyła prob_threshold")
        return
    log.info("  %4s | %15s | %7s | %6s | %5s | %6s | %5s | %5s | %5s | %5s | %5s | %7s | %s", "evt",
             "start–koniec", "szczyt", "czas s", "max P", "kolor", "Hz", "SNR", "belka", "odbić", "tryb",
             "pakiety", "plik szczytowy")
    for eid in sorted(events):
        e = events[eid]
        peak = e.peak_file or ("(bez --save-debug)" if not debug_dir else "-")
        log.info("  %4d | %7d–%-7d | %7d | %6.2f | %5.2f | %6s | %5.1f | %5.1f | %5s | %5d | %5s | %7d | %s",
                 eid, e.start_frame, e.end_frame, e.peak_frame, (e.end_frame - e.start_frame + 1) / fps,
                 e.peak_prob, e.dominant_color, e.hz_estimate, e.snr_estimate, "tak" if e.paired else "-",
                 e.reflections, e.dominant_mode, e.packets, peak)
    total = sum(e.end_frame - e.start_frame + 1 for e in events.values()) / fps
    log.info("  Razem: %d zdarzeń, %.1f s nagrania oflagowane", len(events), total)


if __name__ == "__main__":
    main()
