"""GŁÓWNE wejście dla części A: wywołanie naszej kaskady z ich pętli po klatkach.

    reader = VideoReader("videos/film.mp4", config["video"])           # klatki ROBOCZE (np. 4K -> 1080p)
    verifier = EmergencyVerifier(config, fps=reader.info.fps, scale=reader.info.scale)
    writer = OutputWriter(config, "videos/film.mp4", fps=reader.info.fps)   # opcjonalnie
    for frame_id, timestamp_s, frame in reader:                         # pętla części A
        candidates = ...                                                # list[BeaconCandidate]
        result = verifier.process(frame, frame_id, timestamp_s, candidates)
        writer.write(frame, result)
    writer.close(verifier.stats())

Ścieżka „pojazd najpierw”: co `full_frame.interval_s` process() sam uruchamia YOLO na pełnej
klatce. Górne części znalezionych pojazdów zwraca `verifier.focus_rois()` – część A może tam
szukać koguta czulej (opcjonalnie; przekazujemy je przed znalezieniem kandydatów następnej klatki).

Klatka idzie przez referencję i NIE jest modyfikowana. Ramki kandydatów są w pikselach
klatki, którą dostajemy (roboczej); JSONL przelicza je na piksele oryginału (`scale`). Wołać na KAŻDEJ klatce,
także z pustą listą kandydatów – wtedy alarm może się wyłączyć.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.config import resolve_path, seconds_to_frames
from src.fusion.cascade import CascadeContext, Funnel, run_cascade
from src.fusion.feature_classifier import FeatureClassifier, thresholds_from_config
from src.fusion.box_smoother import VehicleSmoother
from src.fusion.full_frame import FullFrameScout
from src.fusion.match import ClassRoles, VehicleMemory
from src.fusion.temporal import TemporalFilter, group_into_vehicles
from src.inference.roi_verifier import RoiVerifier
from src.inference.vehicle_detector import VehicleDetector
from src.pipeline.draw import annotate
from src.pipeline.static_mask import StaticMask
from src.pipeline.timing import FpsMeter, StageTimer
from src.pipeline.video_io import JsonlWriter, VideoWriter, probe_video
from src.tracking.tracker import IoUTracker
from src.types import BeaconCandidate, Box, FrameResult

log = logging.getLogger(__name__)


def create_detector(config: dict[str, Any]) -> VehicleDetector:
    """Detektor z rozgrzewką (kompilacja modelu nie wlicza się do FPS)."""
    detector = VehicleDetector(config)
    detector.warmup()
    return detector


def low_fps_warnings(fps: float, threshold: float) -> list[str]:
    """Ostrzeżenie dla filmów o niskim FPS (pokazywane w logu i we frontendzie)."""
    if fps >= threshold:
        return []
    return [f"Niski FPS filmu ({fps:.1f} < {threshold}): migania > {fps / 4:.1f} Hz nie da się wiarygodnie "
            f"zmierzyć (pomijane), większa waga regularności migania – możliwe opóźnienia i pomyłki."]


class EmergencyVerifier:
    """Kaskada części B dla jednego filmu: tracking -> cechy -> YOLO na ROI -> histereza."""

    def __init__(self, config: dict[str, Any], fps: float, detector: VehicleDetector | None = None,
                 scale: tuple[float, float] = (1.0, 1.0)) -> None:
        self.config, self.scale = config, scale
        self.roles = ClassRoles(config["classes"])
        self.tracker = IoUTracker(config["tracker"], fps)
        self.detector = detector or create_detector(config)
        self.scout = FullFrameScout(self.detector, config, self.roles, fps)
        self.verifier = RoiVerifier(self.detector, config["detector"], fps, self.scout)
        self.lightbar_seen: dict[int, int] = {}   # pamięć koguta per tor (cascade.lightbar_hold_s)
        self.lightbar_hold = seconds_to_frames(config["cascade"].get("lightbar_hold_s", 0.0), fps)
        self.last_frame_id, self.frame_size = -1, (0, 0)
        self.full_frame_fresh = False
        self.temporal = TemporalFilter(config["temporal"], fps)
        self.smoother = VehicleSmoother(config["temporal"]["box_smoothing"], fps)
        self.vehicle_memory = VehicleMemory(seconds_to_frames(config["match"]["confirm_memory_s"], fps))
        self.thresholds = thresholds_from_config(config["feature_classifier"])
        self.classifier = FeatureClassifier(config["feature_classifier"], fps,
                                            config["video"]["low_fps_threshold"])
        self.funnel = Funnel()
        self.timer = StageTimer()
        self.frames = 0
        # Maska OSD / maski auta – dostępna dla części A (verifier.static_mask.array).
        self.static_mask = StaticMask(config["static_mask"], fps)
        self.warnings = low_fps_warnings(fps, config["video"]["low_fps_threshold"])
        for warning in self.warnings:
            log.warning(warning)

    def process(self, frame: np.ndarray, frame_id: int, timestamp_s: float,
                candidates: list[BeaconCandidate]) -> FrameResult:
        """Wynik dla jednej klatki (BGR uint8, pełna rozdzielczość, tylko do odczytu)."""
        self.frames += 1
        self.funnel.add("0_klatki")
        self.last_frame_id, self.frame_size = frame_id, (frame.shape[1], frame.shape[0])
        with self.timer.stage("1c_yolo_pelna_klatka"):
            self.full_frame_fresh = self.scout.update(frame, frame_id)   # ścieżka „pojazd najpierw”
            if self.full_frame_fresh:
                self.funnel.add("0c_detekcje_pelnoklatkowe")
        with self.timer.stage("1b_maska_statyczna"):
            self.static_mask.update(frame, frame_id)
            candidates = self._outside_mask(candidates)
        decisions = []
        if not candidates:
            # Nic nie miga – żadnych obliczeń, tylko histereza (żeby alarm mógł zgasnąć).
            self.funnel.add("0_klatki_bez_kandydatow")
            self.verifier.forget(self.tracker.update([], frame_id))
        else:
            decisions = self._run_cascade(frame, frame_id, candidates)
        return self._finish(frame_id, timestamp_s, decisions)

    def focus_rois(self) -> list[Box]:
        """Górne części pojazdów z ostatniej detekcji pełnoklatkowej (dla BeaconSource / części A)."""
        return self.scout.focus_rois(self.last_frame_id, *self.frame_size)

    def _outside_mask(self, candidates: list[BeaconCandidate]) -> list[BeaconCandidate]:
        """Odrzuca kandydatów w obszarach pomijanych (OSD, maska auta)."""
        kept = [c for c in candidates if not self.static_mask.contains(c.box)]
        self.funnel.add("0b_kandydaci_w_masce", len(candidates) - len(kept))
        return kept

    def _run_cascade(self, frame: np.ndarray, frame_id: int, candidates: list[BeaconCandidate]) -> list:
        with self.timer.stage("2_tracking"):
            self.verifier.forget(self.tracker.update(candidates, frame_id))
        with self.timer.stage("3_kaskada_z_yolo"):
            self.verifier.set_frame(frame, frame_id)
            ctx = CascadeContext(self.classifier, self.roles, self.config, frame.shape[1], frame.shape[0],
                                 memory=self.vehicle_memory, frame_id=frame_id,
                                 lightbar_seen=self.lightbar_seen, lightbar_hold_frames=self.lightbar_hold)
            self._forget_old_lightbars(frame_id)
            return run_cascade(candidates, self.thresholds, self.verifier, ctx, self.funnel)

    def _forget_old_lightbars(self, frame_id: int) -> None:
        """Usuwa z pamięci koguta tory, których potwierdzenie już wygasło."""
        for tid in [t for t, seen in self.lightbar_seen.items() if frame_id - seen > self.lightbar_hold]:
            del self.lightbar_seen[tid]

    def _finish(self, frame_id: int, timestamp_s: float, decisions: list) -> FrameResult:
        with self.timer.stage("4_wygladzanie"):
            active = self.temporal.update(decisions, frame_id)
            vehicles = group_into_vehicles(active, self.config["temporal"]["group_iou"])
            fresh = self.scout.vehicles(frame_id) if self.full_frame_fresh else None
            vehicles = self.smoother.update(vehicles, frame_id, fresh)
        detections = self.verifier.last_detections if decisions else []
        result = FrameResult(frame_id, timestamp_s, vehicles, scale=self.scale,
                             debug={"decisions": decisions, "detections": detections,
                                    "static_mask": self.static_mask,
                                    "full_frame_ran": self.full_frame_fresh})
        self.funnel.add("6_klatki_z_alarmem", int(result.emergency_active))
        return result

    def stats(self) -> dict[str, Any]:
        """Statystyki do stats.json: lejek, czasy etapów, ile razy uruchomiono YOLO."""
        times = self.timer.summary_ms(self.frames)
        times["3a_w_tym_yolo"] = round(1000 * self.verifier.inference_s / max(self.frames, 1), 3)
        return {"models": self.detector.describe(),
                "stage_ms_per_frame": dict(sorted(times.items())),
                "yolo_roi_runs": self.verifier.inference_runs,
                "yolo_full_frame_runs": self.scout.runs,
                "yolo_roi_skipped_known_vehicle": self.scout.roi_skipped,
                "warnings": self.warnings,
                "osd_boxes": [b.to_list() for b in self.static_mask.osd_boxes],
                "funnel": dict(sorted(self.funnel.counts.items()))}


def decision_record(d: Any, scale: tuple[float, float]) -> dict[str, Any]:
    """Jeden kandydat w debug.jsonl: co przyszło z części A i dlaczego tak zdecydowaliśmy."""
    cand = d.candidate
    return {"track_id": cand.track_id, "box": cand.box.scale(*scale).to_list(),
            "score_a": round(float(cand.score), 4), "feature_score": round(float(d.feature_score), 4),
            "zone": d.zone.value, "rules": d.rules, "yolo": d.yolo_source,
            "vehicle_detected": d.vehicle_detected, "alarm": d.alarm, "reason": d.reason,
            "confidence": round(float(d.confidence), 4),
            "features": {k: v for k, v in cand.features.to_dict().items()
                         if v is not None and isinstance(v, (int, float, str, bool))}}


def debug_record(result: FrameResult) -> dict[str, Any]:
    """Linia debug.jsonl dla klatki z kandydatami (ramki w pikselach oryginału, jak w frames.jsonl)."""
    return {"frame_id": result.frame_id, "timestamp_s": round(result.timestamp_s, 4),
            "emergency_active": result.emergency_active,
            "full_frame_ran": bool(result.debug.get("full_frame_ran")),
            "candidates": [decision_record(d, result.scale) for d in result.debug["decisions"]]}


@dataclass
class RunSummary:
    output_dir: Path
    video_path: Path | None
    jsonl_path: Path
    stats_path: Path
    stats: dict[str, Any]


class OutputWriter:
    """Wyjścia z regulaminu: wideo z adnotacjami i FPS, JSONL per klatka, stats.json.

    Rysuje na KOPII klatki (oryginał należy do części A) i tylko wtedy, gdy jest po co.
    FPS = odstęp między kolejnymi write(), czyli czas CAŁEJ pętli (dekodowanie, część A, B, zapis).
    """

    def __init__(self, config: dict[str, Any], video_path: str | Path, fps: float | None = None,
                 output_dir: str | Path | None = None) -> None:
        self.config, self.video_path = config, Path(video_path)
        self.out_dir = Path(output_dir) if output_dir else self._default_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps or probe_video(video_path, config["video"]).fps
        self.jsonl = JsonlWriter(self.out_dir / "frames.jsonl", config["output"]["jsonl_buffer_lines"])
        self.debug_jsonl = JsonlWriter(self.out_dir / "debug.jsonl", config["output"]["jsonl_buffer_lines"])             if config["output"].get("debug_jsonl") else None
        self.video: VideoWriter | None = None
        self.fps_meter = FpsMeter(config["output"]["fps_window_s"])
        self.current_fps, self.frames = 0.0, 0
        self.static_mask: StaticMask | None = None
        self.timer = StageTimer()
        self.roles = ClassRoles(config["classes"])

    def _default_dir(self) -> Path:
        """outputs/<film>_<data-czas>/"""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return resolve_path(self.config["output"]["dir"]) / f"{self.video_path.stem}_{stamp}"

    def write(self, frame: np.ndarray, result: FrameResult, annotate_frame: bool = False) -> np.ndarray | None:
        """Zapisuje wynik klatki. Zwraca klatkę z adnotacjami (gdy powstała) – np. do podglądu."""
        self.static_mask = result.debug.get("static_mask", self.static_mask)
        with self.timer.stage("5a_jsonl"):
            self.jsonl.write(json.dumps(result.to_dict()))
            if self.debug_jsonl is not None and result.debug.get("decisions"):
                self.debug_jsonl.write(json.dumps(debug_record(result)))
        annotated = None
        if self.config["output"]["write_video"] or annotate_frame:
            with self.timer.stage("5b_rysowanie"):
                annotated = self._annotate(frame, result)
        if self.config["output"]["write_video"]:
            with self.timer.stage("5c_kodowanie_wideo"):     # tylko oddanie do wątku kodera (czeka, gdy kolejka pełna)
                self._video(frame).write(annotated)
        self.current_fps = self.fps_meter.tick()
        self.frames += 1
        return annotated

    def _annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Jedyna kopia klatki w całym pipelinie – rysujemy na niej, nie na oryginale."""
        return annotate(frame.copy(), result, result.debug.get("decisions", []),
                        result.debug.get("detections", []), self.roles, self.current_fps,
                        self.config["output"]["draw"])

    def _video(self, frame: np.ndarray) -> VideoWriter:
        if self.video is None:   # leniwie – rozmiar bierzemy z pierwszej klatki
            self.video = VideoWriter(self.out_dir / "annotated.mp4", self.fps, frame.shape[1], frame.shape[0],
                                     self.config["output"])
        return self.video

    def close(self, extra_stats: dict[str, Any] | None = None, wall_time_s: float | None = None) -> RunSummary:
        """Domyka pliki i zapisuje stats.json (+ użyty config)."""
        self.jsonl.close()
        if self.debug_jsonl is not None:
            self.debug_jsonl.close()
        if self.video is not None:
            self.video.close()
        stats = self._build_stats(extra_stats or {}, wall_time_s)
        if self.static_mask is not None and self.static_mask.array is not None:
            cv2.imwrite(str(self.out_dir / "static_mask.png"), self.static_mask.array)
        stats_path = self.out_dir / "stats.json"
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        (self.out_dir / "config_used.yaml").write_text(
            yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        log.info("Gotowe: %d klatek, %.1f FPS, klatki z alarmem: %s -> %s", self.frames, stats["fps_pipeline"],
                 stats.get("funnel", {}).get("6_klatki_z_alarmem", "?"), self.out_dir)
        return RunSummary(self.out_dir, self.out_dir / "annotated.mp4" if self.video else None,
                          self.out_dir / "frames.jsonl", stats_path, stats)

    def _build_stats(self, extra: dict[str, Any], wall_time_s: float | None) -> dict[str, Any]:
        stage_ms = {**extra.get("stage_ms_per_frame", {}), **self.timer.summary_ms(self.frames)}
        fps = self.frames / wall_time_s if wall_time_s else self.fps_meter.average()
        encode_ms = round(1000 * self.video.encode_s / max(self.frames, 1), 3) if self.video else None
        return {"video": str(self.video_path), "video_fps": self.fps, "frames": self.frames,
                "video_codec": self.video.codec if self.video else None,
                "video_encode_thread_ms_per_frame": encode_ms,   # praca wątku kodera (poza pętlą)
                "wall_time_s": round(wall_time_s, 3) if wall_time_s else None,
                "fps_pipeline": round(fps, 2), **extra, "stage_ms_per_frame": dict(sorted(stage_ms.items()))}
