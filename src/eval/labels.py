"""Etykiety nagrań testowych: przedziały czasu, w których kogut FAKTYCZNIE miga.

Plik `labels/<film>.json` (nazwa = nazwa filmu bez rozszerzenia):

    {
      "video": "film.mp4",
      "category": "positive",          # positive / negative / hard_negative_dashcam
      "intervals": [
        {"start_s": 2.0, "end_s": 5.0, "first_flash_s": 2.1}   # first_flash_s opcjonalne
      ]
    }

Czytamy też format frontendu (src/eval/kpi.py):
    {"category": ..., "first_flash_s": 2.1, "active_intervals": [[2.0, 5.0], ...]}
(first_flash_s trafia do przedziału, w którym leży). Dla zgodności z pierwotnym planem czytamy też `labels/<film>.csv` z kolumnami
start_s,end_s[,first_flash_s] (kategoria wtedy z liczby przedziałów).
Tworzy je narzędzie `scripts/label_intervals.py`.

Uruchom: python -m src.eval.labels labels/film.json
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

CATEGORIES = ("positive", "negative", "hard_negative_dashcam")


@dataclass
class Interval:
    """Jeden przedział migania koguta (sekundy czasu filmu)."""

    start_s: float
    end_s: float
    first_flash_s: float | None = None   # pierwszy widoczny błysk; None = start_s

    def __post_init__(self) -> None:
        if self.end_s < self.start_s:
            raise ValueError(f"Przedział kończy się przed początkiem: {self.start_s}–{self.end_s}")

    @property
    def reference_s(self) -> float:
        """Od tej chwili liczymy TTAL (czas do alarmu)."""
        return self.first_flash_s if self.first_flash_s is not None else self.start_s

    def contains(self, t: float, tolerance_s: float = 0.0) -> bool:
        return self.start_s - tolerance_s <= t <= self.end_s + tolerance_s


@dataclass
class VideoLabels:
    """Wszystkie etykiety jednego nagrania."""

    video: str
    category: str = "positive"
    intervals: list[Interval] = field(default_factory=list)

    def is_positive(self, t: float) -> bool:
        """Czy w chwili t kogut miga (prawda z etykiet)."""
        return any(i.contains(t) for i in self.intervals)

    def near_boundary(self, t: float, tolerance_s: float) -> bool:
        """Czy t leży w strefie tolerancji wokół początku lub końca przedziału."""
        return tolerance_s > 0 and any(
            abs(t - edge) <= tolerance_s for i in self.intervals for edge in (i.start_s, i.end_s))

    def to_dict(self) -> dict:
        return {"video": self.video, "category": self.category,
                "intervals": [asdict(i) for i in sorted(self.intervals, key=lambda i: i.start_s)]}


def load_labels(path: str | Path) -> VideoLabels:
    """Wczytuje etykiety z .json albo .csv."""
    path = Path(path)
    if path.suffix == ".csv":
        return _load_csv(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    category = data.get("category", "positive")
    if category not in CATEGORIES:
        raise ValueError(f"{path}: nieznana kategoria '{category}' (dozwolone: {CATEGORIES})")
    intervals = [Interval(**item) for item in data.get("intervals", [])]
    intervals += _from_active_intervals(data)
    return VideoLabels(data.get("video", path.stem), category, intervals)


def _from_active_intervals(data: dict) -> list[Interval]:
    """Format frontendu: lista [start, end] + jeden first_flash_s dla całego nagrania."""
    flash = data.get("first_flash_s")
    return [Interval(float(a), float(b), flash if flash is not None and a <= flash <= b else None)
            for a, b in data.get("active_intervals") or []]


def _load_csv(path: Path) -> VideoLabels:
    """CSV start_s,end_s[,first_flash_s] – kategoria: positive, gdy jest choć jeden przedział."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    intervals = [Interval(float(r["start_s"]), float(r["end_s"]),
                          float(r["first_flash_s"]) if r.get("first_flash_s") else None) for r in rows]
    return VideoLabels(path.stem, "positive" if intervals else "negative", intervals)


def save_labels(labels: VideoLabels, path: str | Path) -> Path:
    """Zapisuje etykiety jako JSON (czytelny, do gita)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def find_labels(video_name: str, labels_dir: str | Path) -> Path | None:
    """labels/<film>.json albo labels/<film>.csv dla podanej nazwy/ścieżki filmu."""
    stem = Path(video_name).stem
    for suffix in (".json", ".csv"):
        candidate = Path(labels_dir) / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for arg in sys.argv[1:]:
        labels = load_labels(arg)
        log.info("%s: %s, %d przedziałów", labels.video, labels.category, len(labels.intervals))
        for interval in labels.intervals:
            log.info("  %.2f–%.2f s (pierwszy błysk %.2f s)", interval.start_s, interval.end_s,
                     interval.reference_s)
