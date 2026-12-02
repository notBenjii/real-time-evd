"""Nasza własna pętla po klatkach: PyAV -> BeaconSource (z configu) -> EmergencyVerifier -> OutputWriter.

Ta sama logika co przy wywołaniu z pętli części A (src/api.py) – tutaj tylko pętla.
Służy do testów, frontendu i jako zapas, gdy części A jeszcze nie ma (domyślnie atrapa).

Tryby (--mode):
  benchmark (domyślny) – bez podglądu, maksymalna szybkość; OFICJALNY pomiar FPS
  live      – okno podglądu (spacja = pauza, q = wyjście), --pace realtime|max; plik też zapisywany
  replay    – odtwarza wynik z outputs/<przebieg>/ (plan B na demo)

CLI:
  python -m src.pipeline.run_video videos/film.mp4
  python -m src.pipeline.run_video videos/film.mp4 --mode live --pace realtime
  python -m src.pipeline.run_video outputs/film_20261201-120000 --mode replay      # albo: latest
  python -m src.pipeline.run_video videos/film.mp4 --device GPU --no-video
  python -m src.pipeline.run_video videos/film.mp4 --preset demo          # laptop na prezentacji (iGPU)
  python -m src.pipeline.run_video videos/film.mp4 --set cascade.veto_enabled=true --set temporal.on_delay_s=0.2
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from src.api import EmergencyVerifier, OutputWriter, RunSummary, create_detector
from src.config import load_config, merge_overrides
from src.inference.vehicle_detector import VehicleDetector
from src.interface.beacon_source import create_beacon_source
from src.pipeline.live_view import FrameSlot, Pacer, RunControl, replay, run_with_viewer
from src.pipeline.timing import StageTimer
from src.pipeline.video_io import VideoReader
from src.types import FrameResult

log = logging.getLogger(__name__)

# on_frame(frame_id, liczba_klatek, klatka_z_adnotacjami_lub_None, wynik) – np. postęp we frontendzie
FrameCallback = Callable[[int, int, np.ndarray | None, FrameResult], None]

__all__ = ["process_video", "RunSummary", "FrameCallback"]


def process_video(video_path: str | Path, config: dict[str, Any], on_frame: FrameCallback | None = None,
                  overrides: dict[str, Any] | None = None, output_dir: Path | None = None,
                  max_frames: int | None = None, detector: VehicleDetector | None = None,
                  annotate_preview: bool = False, mode: str = "benchmark", pace: str = "max",
                  control: RunControl | None = None) -> RunSummary:
    """Przetwarza cały film i zapisuje wyniki. Zwraca ścieżki i statystyki.

    `control` (pauza/stop z okna) i `pace` (realtime/max) są dla trybu live.
    """
    config = merge_overrides(config, overrides)
    pacer = Pacer(pace)
    reader = VideoReader(video_path, config["video"])
    source = create_beacon_source(config)
    source.reset()
    verifier = EmergencyVerifier(config, reader.info.fps, detector or create_detector(config),
                                 scale=reader.info.scale)
    source.configure(reader.info.fps, verifier.static_mask)
    writer = OutputWriter(config, video_path, reader.info.fps, output_dir)
    beacon_timer = StageTimer()
    start = time.perf_counter()
    try:
        for frame_id, timestamp_s, frame in reader:
            if max_frames is not None and frame_id >= max_frames:
                break
            if control is not None and not control.wait_if_paused():
                break
            pacer.wait(timestamp_s, control.paused_s if control else 0.0)
            verifier.static_mask.update(frame, frame_id)   # maska gotowa, zanim BeaconSource jej użyje
            source.set_focus_rois(verifier.focus_rois())  # „pojazd najpierw”: dachy znanych pojazdów
            with beacon_timer.stage("1_beacon"):
                candidates = source.get_candidates(frame, frame_id, timestamp_s)
            result = verifier.process(frame, frame_id, timestamp_s, candidates)
            annotated = writer.write(frame, result, annotate_frame=annotate_preview)
            if on_frame:
                on_frame(frame_id, reader.info.frame_count, annotated, result)
    finally:
        reader.close()
    stats = _merge_stats(verifier, beacon_timer, reader, config)
    stats.update({"mode": mode, "pace": pace})
    return writer.close(stats, time.perf_counter() - start)


def _merge_stats(verifier: EmergencyVerifier, beacon_timer: StageTimer, reader: VideoReader,
                 config: dict[str, Any]) -> dict:
    """Statystyki kaskady + dekodowanie + czas BeaconSource (z częścią A mierzy go część A)."""
    stats = verifier.stats()
    for name, seconds in reader.timing_s().items():
        beacon_timer.add(name, seconds)
    stats["stage_ms_per_frame"].update(beacon_timer.summary_ms(verifier.frames))
    info = reader.info
    stats.update({"beacon_source": config["beacon"]["source"], "decoder": info.backend,
                  "deterministic": bool(config.get("deterministic")),
                  "preset": config.get("active_preset"),
                  "source_resolution": [info.source_width, info.source_height],
                  "work_resolution": [info.width, info.height]})
    return stats


def deterministic_overrides(enabled: bool) -> dict[str, Any]:
    """Tryb powtarzalny: asynchroniczna pełna klatka jest odbierana „gdy gotowa”, więc to, w której
    klatce dociera wynik, zależy od obciążenia komputera – a to zmienia ścieżkę wycinków i zdarzenia
    na granicy progów. Synchronicznie ten sam film + config = ten sam wynik."""
    return {"full_frame.async_inference": False, "deterministic": True} if enabled else {}


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """--set klucz.podklucz=wartość (wartość parsowana jak YAML: liczby, true/false, listy)."""
    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"--set wymaga formatu klucz=wartość, dostałem '{pair}'")
        overrides[key] = yaml.safe_load(value)
    return overrides


def device_overrides(config: dict[str, Any], devices: list[str] | None) -> dict[str, str]:
    """--device GPU (wszystkie modele) albo --device vehicle_model=GPU --device lightbar_model=NPU."""
    overrides = {}
    for item in devices or []:
        name, sep, device = item.partition("=")
        targets = [name] if sep else list(config["detector"]["models"])
        for model in targets:
            if model not in config["detector"]["models"]:
                raise SystemExit(f"--device: nieznany model '{model}' (są: {list(config['detector']['models'])})")
            overrides[f"detector.models.{model}.device"] = device if sep else item
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wykrywanie aktywnych pojazdów uprzywilejowanych na MP4.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("video", type=Path, help="plik MP4 (replay: katalog przebiegu albo 'latest')")
    parser.add_argument("--mode", choices=["benchmark", "live", "replay"], default="benchmark")
    parser.add_argument("--pace", choices=["realtime", "max"], default="realtime",
                        help="tryb live: tempo nagrania (realtime) albo jak najszybciej (max)")
    parser.add_argument("--config", type=Path, default=None, help="inny plik konfiguracji")
    parser.add_argument("--preset", default=None, help="preset z config.yaml -> presets, np. demo "
                                                         "(domyślnie: zmienna EVD_PRESET)")
    parser.add_argument("--device", action="append", default=None, metavar="URZĄDZENIE|MODEL=URZĄDZENIE",
                        help="CPU / GPU / NPU / AUTO dla wszystkich modeli albo np. lightbar_model=NPU")
    parser.add_argument("--no-video", action="store_true", help="bez zapisu wideo (czysty pomiar FPS)")
    parser.add_argument("--deterministic", action="store_true",
                        help="wynik niezależny od obciążenia komputera (synchroniczna pełna klatka) – do porównań "
                             "i strojenia; wolniej, więc nie do pomiaru FPS")
    parser.add_argument("--explain", action="store_true",
                        help="pokaż na nagraniu KAŻDEGO kandydata na kogut z werdyktem i powodem")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="katalog wyjściowy (domyślnie outputs/...)")
    parser.add_argument("--set", action="append", default=[], metavar="KLUCZ=WARTOŚĆ",
                        help="nadpisanie parametru configu, można wiele razy")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    overrides = parse_overrides(args.set)
    if args.mode == "replay":
        replay(latest_run() if str(args.video) == "latest" else args.video)
        return
    config = load_config(args.config, args.preset)
    overrides.update(device_overrides(config, args.device))
    if args.no_video:
        overrides["output.write_video"] = False
    overrides.update(deterministic_overrides(args.deterministic))
    if args.explain:
        overrides["output.draw.explain"] = True
    if args.mode == "benchmark":
        process_video(args.video, config, overrides=overrides, output_dir=args.out, max_frames=args.max_frames)
        return
    run_live(args.video, config, overrides, args.out, args.max_frames, args.pace)


def run_live(video: Path, config: dict[str, Any], overrides: dict[str, Any], out: Path | None,
             max_frames: int | None, pace: str) -> RunSummary:
    """Tryb live: pipeline w wątku roboczym, okno pokazuje najnowszą gotową klatkę."""
    def work(slot: FrameSlot, control: RunControl) -> RunSummary:
        return process_video(video, config, overrides=overrides, output_dir=out, max_frames=max_frames,
                             annotate_preview=True, mode="live", pace=pace, control=control,
                             on_frame=lambda _fid, _total, annotated, _res: slot.put(annotated))
    return run_with_viewer(work, f"live: {video.name} ({pace})")


def latest_run() -> Path:
    """Najnowszy katalog przebiegu z wideo w outputs/."""
    from src.config import resolve_path
    runs = sorted((p.parent for p in resolve_path(config_output_dir()).glob("*/annotated.mp4")),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("Brak przebiegów z wideo w outputs/")
    return runs[-1]


def config_output_dir() -> str:
    return load_config()["output"]["dir"]


if __name__ == "__main__":
    main()
