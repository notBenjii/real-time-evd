"""Przebiegi zapisane w outputs/: lista, wczytanie wyników bez ponownego liczenia."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import resolve_path
from src.eval.kpi import Kpi, compute_kpi, load_labels, read_jsonl


@dataclass
class Run:
    """Wynik jednego przebiegu (katalog outputs/<film>_<czas>/)."""

    dir: Path
    stats: dict[str, Any]
    frames: pd.DataFrame                 # frame_id, timestamp_s, emergency_active, confidence, vehicles
    labels: dict[str, Any] | None
    kpi: Kpi | None

    @property
    def video(self) -> Path | None:
        path = self.dir / "annotated.mp4"
        return path if path.exists() else None


def list_runs(output_dir: str = "outputs") -> list[Path]:
    """Katalogi przebiegów od najnowszego."""
    runs = [p.parent for p in resolve_path(output_dir).glob("*/stats.json")]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def frames_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """JSONL -> tabela; confidence = najwyższa pewność w klatce (0, gdy brak alarmu)."""
    return pd.DataFrame({
        "frame_id": [r["frame_id"] for r in rows],
        "timestamp_s": [r["timestamp_s"] for r in rows],
        "emergency_active": [r["emergency_active"] for r in rows],
        "confidence": [max((v["confidence"] for v in r["vehicles"]), default=0.0) for r in rows],
        "vehicles": [len(r["vehicles"]) for r in rows],
    })


def load_run(run_dir: Path) -> Run:
    """Wczytuje stats.json, frames.jsonl i (jeśli są) oznaczenia + KPI."""
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    rows = read_jsonl(run_dir / "frames.jsonl")
    labels = load_labels(stats["video"])
    kpi = compute_kpi(rows, labels, stats.get("fps_pipeline")) if labels else None
    return Run(run_dir, stats, frames_table(rows), labels, kpi)
