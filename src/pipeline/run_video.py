"""Główny pipeline: MP4 -> wideo z adnotacjami + JSONL per klatka + stats.json.

CLI:
  python -m src.pipeline.run_video videos/film.mp4
  python -m src.pipeline.run_video videos/film.mp4 --device GPU --no-video
  python -m src.pipeline.run_video videos/film.mp4 --set cascade.veto_enabled=true --set temporal.on_delay_s=0.2

Z kodu (np. frontend):
  summary = process_video("videos/film.mp4", load_config(), on_frame=callback)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from src.config import load_config, merge_overrides, resolve_path
from src.fusion.cascade import CascadeContext, Decision, Funnel, run_cascade
from src.fusion.feature_classifier import FeatureClassifier, thresholds_from_config
from src.fusion.match import ClassRoles
from src.fusion.temporal import TemporalFilter, group_into_vehicles
from src.inference.roi_verifier import RoiVerifier
from src.inference.vehicle_detector import VehicleDetector
from src.interface.beacon_source import create_beacon_source
from src.pipeline.draw import annotate
from src.pipeline.timing import FpsMeter, StageTimer
from src.pipeline.video_io import JsonlWriter, VideoInfo, VideoReader, VideoWriter
from src.tracking.tracker import IoUTracker
from src.types import FrameResult

log = logging.getLogger(__name__)

# on_frame(frame_id, liczba_klatek, klatka_z_adnotacjami, wynik) – np. pasek postępu we frontendzie
FrameCallback = Callable[[int, int, np.ndarray, FrameResult], None]


@dataclass
class RunSummary:
    output_dir: Path
    video_path: Path | None
    jsonl_path: Path
    stats_path: Path
    stats: dict[str, Any] = field(default_factory=dict)


class Pipeline:
    """Wszystkie elementy pipeline'u dla jednego filmu (stan trackerów, cache, histereza)."""

    def __init__(self, config: dict[str, Any], info: VideoInfo, detector: VehicleDetector) -> None:
        self.config = config
        self.roles = ClassRoles(config["classes"])
        self.beacon = create_beacon_source(config)
        self.beacon.reset()
        self.tracker = IoUTracker(config["tracker"], info.fps)
        self.verifier = RoiVerifier(detector, config["detector"], info.fps)
        self.temporal = TemporalFilter(config["temporal"], info.fps)
        self.thresholds = thresholds_from_config(config["feature_classifier"])
        self.ctx = CascadeContext(FeatureClassifier(config["feature_classifier"]), self.roles,
                                  config, info.width, info.height)
        self.funnel = Funnel()
        self.timer = StageTimer()

    def process_frame(self, frame: np.ndarray, frame_id: int,
                      timestamp_s: float) -> tuple[FrameResult, list[Decision]]:
        """Jedna klatka przez całą kaskadę."""
        with self.timer.stage("1_beacon"):
            candidates = self.beacon.get_candidates(frame, frame_id, timestamp_s)
        with self.timer.stage("2_tracking"):
            self.verifier.forget(self.tracker.update(candidates, frame_id))
        with self.timer.stage("3_kaskada_z_yolo"):
            self.verifier.set_frame(frame, frame_id)
            decisions = run_cascade(candidates, self.thresholds, self.verifier, self.ctx, self.funnel)
        with self.timer.stage("4_wygladzanie"):
            active = self.temporal.update(decisions, frame_id)
            vehicles = group_into_vehicles(active, self.config["temporal"]["group_iou"])
        result = FrameResult(frame_id, timestamp_s, vehicles)
        self.funnel.add("6_klatki_z_alarmem", int(result.emergency_active))
        return result, decisions


def make_output_dir(video_path: Path, config: dict[str, Any]) -> Path:
    """outputs/<film>_<data-czas>/"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = resolve_path(config["output"]["dir"]) / f"{video_path.stem}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def create_detector(config: dict[str, Any]) -> VehicleDetector:
    """Detektor z rozgrzewką (kompilacja modelu nie wlicza się do FPS)."""
    detector = VehicleDetector(config["detector"], config["classes"])
    detector.warmup()
    return detector


def process_video(video_path: str | Path, config: dict[str, Any], on_frame: FrameCallback | None = None,
                  overrides: dict[str, Any] | None = None, output_dir: Path | None = None,
                  max_frames: int | None = None, detector: VehicleDetector | None = None) -> RunSummary:
    """Przetwarza cały film i zapisuje wyniki. Zwraca ścieżki i statystyki."""
    config = merge_overrides(config, overrides)
    video_path = Path(video_path)
    reader = VideoReader(video_path)
    out_dir = output_dir or make_output_dir(video_path, config)
    pipeline = Pipeline(config, reader.info, detector or create_detector(config))
    writer = VideoWriter(out_dir / "annotated.mp4", reader.info, config["output"]) \
        if config["output"]["write_video"] else None
    jsonl = JsonlWriter(out_dir / "frames.jsonl", config["output"]["jsonl_buffer_lines"])
    try:
        frames, wall_s = run_loop(reader, pipeline, writer, jsonl, on_frame, max_frames)
    finally:
        reader.close()
        jsonl.close()
        if writer:
            writer.close()
    return finish_run(out_dir, video_path, reader.info, pipeline, frames, wall_s, config, writer is not None)


def run_loop(reader: VideoReader, pipeline: Pipeline, writer: VideoWriter | None, jsonl: JsonlWriter,
             on_frame: FrameCallback | None, max_frames: int | None) -> tuple[int, float]:
    """Pętla po klatkach. FPS mierzony dla CAŁOŚCI (odczyt, kaskada, rysowanie, zapis)."""
    draw_cfg = pipeline.config["output"]["draw"]
    fps_meter = FpsMeter(pipeline.config["output"]["fps_window_s"])
    fps, frames, start = 0.0, 0, time.perf_counter()
    for frame_id, timestamp_s, frame in reader:
        if max_frames is not None and frame_id >= max_frames:
            break
        result, decisions = pipeline.process_frame(frame, frame_id, timestamp_s)
        with pipeline.timer.stage("5_zapis"):
            jsonl.write(json.dumps(result.to_dict()))
            if writer or on_frame:
                annotate(frame, result, decisions, pipeline.verifier.last_detections, pipeline.roles, fps,
                         draw_cfg)
            if writer:
                writer.write(frame)
        if on_frame:
            on_frame(frame_id, reader.info.frame_count, frame, result)
        fps = fps_meter.tick()
        frames += 1
    return frames, time.perf_counter() - start


def finish_run(out_dir: Path, video_path: Path, info: VideoInfo, pipeline: Pipeline, frames: int,
               wall_s: float, config: dict[str, Any], wrote_video: bool) -> RunSummary:
    """Zapisuje stats.json i użyty config, loguje podsumowanie."""
    stats = build_stats(video_path, info, pipeline, frames, wall_s, config)
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                              encoding="utf-8")
    log.info("Gotowe: %d klatek, %.1f FPS (%s), klatki z alarmem: %d -> %s", frames, stats["fps_pipeline"],
             stats["device"], stats["funnel"].get("6_klatki_z_alarmem", 0), out_dir)
    return RunSummary(out_dir, out_dir / "annotated.mp4" if wrote_video else None,
                      out_dir / "frames.jsonl", stats_path, stats)


def build_stats(video_path: Path, info: VideoInfo, pipeline: Pipeline, frames: int, wall_s: float,
                config: dict[str, Any]) -> dict[str, Any]:
    """Statystyki przebiegu: FPS, czasy etapów, lejek kaskady."""
    pipeline.timer.add("3a_w_tym_yolo", pipeline.verifier.inference_s)
    return {
        "video": str(video_path),
        "video_fps": info.fps,
        "resolution": [info.width, info.height],
        "frames": frames,
        "device": config["detector"]["device"],
        "beacon_source": config["beacon"]["source"],
        "wall_time_s": round(wall_s, 3),
        "fps_pipeline": round(frames / wall_s, 2) if wall_s > 0 else 0.0,
        "stage_ms_per_frame": dict(sorted(pipeline.timer.summary_ms(frames).items())),
        "yolo_roi_runs": pipeline.verifier.inference_runs,
        "funnel": dict(sorted(pipeline.funnel.counts.items())),
    }


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """--set klucz.podklucz=wartość (wartość parsowana jak YAML: liczby, true/false, listy)."""
    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"--set wymaga formatu klucz=wartość, dostałem '{pair}'")
        overrides[key] = yaml.safe_load(value)
    return overrides


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Wykrywanie aktywnych pojazdów uprzywilejowanych na MP4.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("video", type=Path, help="ścieżka do pliku MP4")
    parser.add_argument("--config", type=Path, default=None, help="inny plik konfiguracji")
    parser.add_argument("--device", default=None, help="CPU / GPU / NPU / AUTO (nadpisuje config)")
    parser.add_argument("--no-video", action="store_true", help="bez zapisu wideo (czysty pomiar FPS)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="katalog wyjściowy (domyślnie outputs/...)")
    parser.add_argument("--set", action="append", default=[], metavar="KLUCZ=WARTOŚĆ",
                        help="nadpisanie parametru configu, można wiele razy")
    args = parser.parse_args()
    overrides = parse_overrides(args.set)
    if args.device:
        overrides["detector.device"] = args.device
    if args.no_video:
        overrides["output.write_video"] = False
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    process_video(args.video, load_config(args.config), overrides=overrides, output_dir=args.out,
                  max_frames=args.max_frames)


if __name__ == "__main__":
    main()
