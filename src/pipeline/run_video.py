"""Nasza własna pętla po klatkach: PyAV -> BeaconSource (z configu) -> EmergencyVerifier -> OutputWriter.

Ta sama logika co przy wywołaniu z pętli części A (src/api.py) – tutaj tylko pętla.
Służy do testów, frontendu i jako zapas, gdy części A jeszcze nie ma (domyślnie atrapa).

CLI:
  python -m src.pipeline.run_video videos/film.mp4
  python -m src.pipeline.run_video videos/film.mp4 --device GPU --no-video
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
                  annotate_preview: bool = False) -> RunSummary:
    """Przetwarza cały film i zapisuje wyniki. Zwraca ścieżki i statystyki."""
    config = merge_overrides(config, overrides)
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
            verifier.static_mask.update(frame, frame_id)   # maska gotowa, zanim BeaconSource jej użyje
            with beacon_timer.stage("1_beacon"):
                candidates = source.get_candidates(frame, frame_id, timestamp_s)
            result = verifier.process(frame, frame_id, timestamp_s, candidates)
            annotated = writer.write(frame, result, annotate_frame=annotate_preview)
            if on_frame:
                on_frame(frame_id, reader.info.frame_count, annotated, result)
    finally:
        reader.close()
    return writer.close(_merge_stats(verifier, beacon_timer, reader, config), time.perf_counter() - start)


def _merge_stats(verifier: EmergencyVerifier, beacon_timer: StageTimer, reader: VideoReader,
                 config: dict[str, Any]) -> dict:
    """Statystyki kaskady + dekodowanie + czas BeaconSource (z częścią A mierzy go część A)."""
    stats = verifier.stats()
    for name, seconds in reader.timing_s().items():
        beacon_timer.add(name, seconds)
    stats["stage_ms_per_frame"].update(beacon_timer.summary_ms(verifier.frames))
    info = reader.info
    stats.update({"beacon_source": config["beacon"]["source"], "decoder": info.backend,
                  "source_resolution": [info.source_width, info.source_height],
                  "work_resolution": [info.width, info.height]})
    return stats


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
    parser.add_argument("video", type=Path, help="ścieżka do pliku MP4")
    parser.add_argument("--config", type=Path, default=None, help="inny plik konfiguracji")
    parser.add_argument("--device", action="append", default=None, metavar="URZĄDZENIE|MODEL=URZĄDZENIE",
                        help="CPU / GPU / NPU / AUTO dla wszystkich modeli albo np. lightbar_model=NPU")
    parser.add_argument("--no-video", action="store_true", help="bez zapisu wideo (czysty pomiar FPS)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="katalog wyjściowy (domyślnie outputs/...)")
    parser.add_argument("--set", action="append", default=[], metavar="KLUCZ=WARTOŚĆ",
                        help="nadpisanie parametru configu, można wiele razy")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    overrides = parse_overrides(args.set)
    config = load_config(args.config)
    overrides.update(device_overrides(config, args.device))
    if args.no_video:
        overrides["output.write_video"] = False
    process_video(args.video, config, overrides=overrides, output_dir=args.out,
                  max_frames=args.max_frames)


if __name__ == "__main__":
    main()
