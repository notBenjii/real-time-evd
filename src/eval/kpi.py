"""KPI z regulaminu na podstawie wyniku (frames.jsonl) i oznaczeń nagrania (labels/<film>.json).

Format oznaczeń:
  {"video": "film.mp4",
   "category": "positive" | "negative" | "hard_negative_dashcam",
   "first_flash_s": 2.0,                      # null dla nagrań bez koguta
   "active_intervals": [[2.0, 5.0], ...]}     # przedziały „aktywny kogut” [s]

KPI: czas od pierwszego błysku do alarmu [ms], F1 na poziomie klatek, odsetek fałszywych
alarmów (klatki z alarmem poza przedziałami / wszystkie klatki bez koguta), FPS.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config import resolve_path
from src.eval.labels import find_labels
from src.eval.labels import load_labels as parse_labels

CATEGORIES = ("positive", "negative", "hard_negative_dashcam")


@dataclass
class Kpi:
    frames: int
    time_to_alarm_ms: float | None     # None: nie było alarmu po pierwszym błysku (albo brak koguta)
    precision: float
    recall: float
    f1: float
    false_alarm_rate: float            # ułamek klatek bez koguta, w których był alarm
    fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def labels_path(video: str | Path, labels_dir: str = "labels") -> Path:
    return resolve_path(labels_dir) / f"{Path(video).stem}.json"


def load_labels(video: str | Path, labels_dir: str = "labels") -> dict[str, Any] | None:
    """Oznaczenia nagrania (w formacie z docstringu) albo None, gdy ich nie ma.

    Parsowanie w jednym miejscu (src/eval/labels.py), więc działają też pliki ze
    scripts/label_intervals.py (klucz "intervals") i CSV.
    """
    path = find_labels(video, resolve_path(labels_dir))
    if path is None:
        return None
    labels = parse_labels(path)
    flashes = [i.reference_s for i in labels.intervals]
    return {"video": labels.video, "category": labels.category,
            "first_flash_s": min(flashes) if flashes else None,
            "active_intervals": [[i.start_s, i.end_s] for i in labels.intervals]}


def is_active(t: float, intervals: list[list[float]]) -> bool:
    return any(start <= t <= end for start, end in intervals)


def compute_kpi(rows: list[dict[str, Any]], labels: dict[str, Any], fps: float | None = None) -> Kpi:
    """KPI dla jednego nagrania; `rows` = linie frames.jsonl."""
    intervals = labels.get("active_intervals") or []
    tp = fp = fn = negatives = 0
    for row in rows:
        truth, pred = is_active(row["timestamp_s"], intervals), row["emergency_active"]
        tp += truth and pred
        fp += pred and not truth
        fn += truth and not pred
        negatives += not truth
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Kpi(len(rows), time_to_alarm_ms(rows, labels.get("first_flash_s")), round(precision, 4),
               round(recall, 4), round(f1, 4), round(fp / negatives, 4) if negatives else 0.0, fps)


def time_to_alarm_ms(rows: list[dict[str, Any]], first_flash_s: float | None) -> float | None:
    """Czas od pierwszego błysku do pierwszego alarmu w czasie filmu (alarm przed błyskiem się nie liczy)."""
    if first_flash_s is None:
        return None
    alarm = next((r["timestamp_s"] for r in rows if r["emergency_active"] and r["timestamp_s"] >= first_flash_s),
                 None)
    return None if alarm is None else round(1000 * (alarm - first_flash_s), 1)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
