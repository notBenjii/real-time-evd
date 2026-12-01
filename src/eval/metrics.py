"""Metryki KPI z regulaminu, liczone z frames.jsonl i etykiet (labels/<film>.json).

- per klatka: precision, recall, F1, odsetek fałszywych alarmów (FP / klatki negatywne),
- epizody alarmu (ciągłe serie klatek z alarmem) i FAŁSZYWE epizody (bez nakładania na przedział),
- TTAL: czas od pierwszego błysku (first_flash_s albo start_s) do pierwszej klatki z alarmem,
  osobno dla każdego przedziału; przedział bez alarmu = „pominięty”.

Czas zawsze z `timestamp_s` w JSONL (czas filmu), więc wynik nie zależy od FPS przetwarzania.
Czyste funkcje bez OpenCV/OpenVINO – testy w tests/test_eval.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Iterable

from src.eval.labels import Interval, VideoLabels

Row = dict[str, Any]   # jedna linia frames.jsonl


@dataclass
class Confusion:
    """Macierz pomyłek per klatka."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    ignored: int = 0      # klatki w strefie tolerancji wokół granic przedziałów

    def add(self, other: "Confusion") -> None:
        for name in ("tp", "fp", "fn", "tn", "ignored"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def scores(self) -> dict[str, float | None]:
        """Precision / recall / F1 / odsetek fałszywych alarmów (None = nie da się policzyć)."""
        precision = _ratio(self.tp, self.tp + self.fp)
        recall = _ratio(self.tp, self.tp + self.fn)
        f1 = None
        if precision is not None and recall is not None:
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return {"precision": precision, "recall": recall, "f1": f1,
                "false_alarm_rate": _ratio(self.fp, self.fp + self.tn)}


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def frame_confusion(rows: list[Row], labels: VideoLabels, tolerance_s: float = 0.0) -> Confusion:
    """Porównuje emergency_active z etykietą dla każdej klatki."""
    result = Confusion()
    for row in rows:
        t, predicted = row["timestamp_s"], bool(row["emergency_active"])
        if labels.near_boundary(t, tolerance_s):
            result.ignored += 1
            continue
        truth = labels.is_positive(t)
        key = ("tp" if truth else "fp") if predicted else ("fn" if truth else "tn")
        setattr(result, key, getattr(result, key) + 1)
    return result


def alarm_episodes(rows: list[Row]) -> list[tuple[float, float]]:
    """Ciągłe serie klatek z alarmem jako (początek, koniec) w sekundach filmu."""
    episodes: list[tuple[float, float]] = []
    start = last = None
    for row in rows:
        if row["emergency_active"]:
            start = row["timestamp_s"] if start is None else start
            last = row["timestamp_s"]
        elif start is not None:
            episodes.append((start, last))
            start = None
    if start is not None:
        episodes.append((start, last))
    return episodes


def false_episodes(episodes: list[tuple[float, float]], intervals: list[Interval],
                   tolerance_s: float = 0.0) -> list[tuple[float, float]]:
    """Epizody alarmu, które nie nakładają się na żaden przedział migania."""
    def overlaps(ep: tuple[float, float], i: Interval) -> bool:
        return ep[0] <= i.end_s + tolerance_s and ep[1] >= i.start_s - tolerance_s
    return [ep for ep in episodes if not any(overlaps(ep, i) for i in intervals)]


def ttal_per_interval(rows: list[Row], intervals: Iterable[Interval]) -> list[float | None]:
    """TTAL [ms] dla każdego przedziału; None = alarm ani razu w trakcie przedziału.

    Alarm włączony już przed pierwszym błyskiem (np. ciągnie się z poprzedniego) daje TTAL = 0.
    """
    result = []
    for interval in intervals:
        hits = [r["timestamp_s"] for r in rows
                if r["emergency_active"] and interval.start_s <= r["timestamp_s"] <= interval.end_s]
        result.append(None if not hits else round(1000 * max(0.0, hits[0] - interval.reference_s), 1))
    return result


def video_duration_s(rows: list[Row], fps: float | None) -> float:
    """Długość nagrania z timestampów (ostatnia klatka trwa 1/FPS)."""
    if not rows:
        return 0.0
    frame_s = 1.0 / fps if fps else 0.0
    return rows[-1]["timestamp_s"] - rows[0]["timestamp_s"] + frame_s


def evaluate_run(rows: list[Row], labels: VideoLabels, stats: dict[str, Any] | None = None,
                 tolerance_s: float = 0.0) -> dict[str, Any]:
    """Wszystkie KPI dla jednego przebiegu (jeden film)."""
    stats = stats or {}
    confusion = frame_confusion(rows, labels, tolerance_s)
    episodes = alarm_episodes(rows)
    false_eps = false_episodes(episodes, labels.intervals, tolerance_s)
    ttal = ttal_per_interval(rows, labels.intervals)
    minutes = video_duration_s(rows, stats.get("video_fps")) / 60
    return {
        "video": labels.video, "category": labels.category, "frames": len(rows),
        "confusion": confusion.__dict__.copy(), **confusion.scores(),
        "alarm_episodes": len(episodes), "false_episodes": len(false_eps),
        "false_episodes_per_min": round(len(false_eps) / minutes, 3) if minutes else None,
        "false_episode_times_s": [[round(a, 3), round(b, 3)] for a, b in false_eps],
        "intervals": len(labels.intervals), "ttal_ms": ttal,
        "missed_intervals": sum(t is None for t in ttal),
        "fps_pipeline": stats.get("fps_pipeline"), "video_fps": stats.get("video_fps"),
        "source_resolution": stats.get("source_resolution"),
    }


def aggregate(results: list[dict[str, Any]], name: str = "RAZEM") -> dict[str, Any]:
    """Łączy wyniki kilku filmów: sumuje macierze pomyłek, uśrednia TTAL i FPS."""
    confusion = Confusion()
    for r in results:
        confusion.add(Confusion(**r["confusion"]))
    ttal = [t for r in results for t in r["ttal_ms"] if t is not None]
    fps = [r["fps_pipeline"] for r in results if r.get("fps_pipeline")]
    false_eps = sum(r["false_episodes"] for r in results)
    return {
        "video": name, "category": "-", "frames": sum(r["frames"] for r in results),
        "confusion": confusion.__dict__.copy(), **confusion.scores(),
        "alarm_episodes": sum(r["alarm_episodes"] for r in results), "false_episodes": false_eps,
        "intervals": sum(r["intervals"] for r in results), "ttal_ms": ttal,
        "missed_intervals": sum(r["missed_intervals"] for r in results),
        "ttal_mean_ms": round(mean(ttal), 1) if ttal else None,
        "ttal_median_ms": round(median(ttal), 1) if ttal else None,
        "fps_pipeline": round(min(fps), 2) if fps else None,   # najgorszy przypadek = uczciwie
    }
