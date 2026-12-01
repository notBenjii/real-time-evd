"""Cechy kandydatów z przebiegów (debug.jsonl) -> CSV do treningu klasyfikatora cech.

Każdy wiersz = jeden kandydat części A w jednej klatce: wektor cech (src/fusion/feature_vector.py)
+ etykieta wstępna z labels/<film>.json: 1 = klatka w przedziale migania koguta, 0 = poza.
Etykieta 0 jest pewna (koguta wtedy nie ma). Etykieta 1 jest SŁABA: w przedziale migania
kandydatem bywa też np. kierunkowskaz – takie wiersze warto przejrzeć (--thumbs zapisuje
miniatury kandydatów; popraw kolumnę `label` i ustaw `label_source` na `manual`).

  python scripts/collect_features.py outputs/all_20261201-120000/*      # przebiegi z debug.jsonl
  python scripts/collect_features.py latest --thumbs --every 5            # miniatury co 5. klatkę

Wynik: data/features/features_<czas>.csv (+ data/features/thumbs/<film>/...jpg).
Przebiegi muszą mieć debug.jsonl (config.yaml -> output.debug_jsonl: true – domyślnie).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_video import resolve_runs  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import VideoLabels, find_labels, load_labels  # noqa: E402
from src.fusion.feature_vector import FEATURE_NAMES, area_frac, feature_vector  # noqa: E402

log = logging.getLogger("collect_features")
META = ["video", "frame_id", "timestamp_s", "track_id", "zone", "alarm", "label", "label_source", "thumb"]


def candidate_rows(run_dir: Path, labels: VideoLabels, every: int) -> Iterator[dict[str, Any]]:
    """Wiersze CSV z debug.jsonl jednego przebiegu (co `every`-ta klatka z kandydatami)."""
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    source_h, work_h = stats["source_resolution"][1], stats["work_resolution"][1]
    scale = work_h / source_h                         # debug.jsonl: ramki w pikselach ORYGINAŁU
    with (run_dir / "debug.jsonl").open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % every:
                continue
            record = json.loads(line)
            for cand in record["candidates"]:
                yield _row(record, cand, labels, source_h, scale)


def _row(record: dict, cand: dict, labels: VideoLabels, source_h: int, scale: float) -> dict[str, Any]:
    """Jeden kandydat -> wiersz: metadane, etykieta wstępna, wektor cech."""
    x0, y0, x1, y1 = cand["box"]
    features = {**cand["features"], "score_a": cand["score_a"]}
    area = area_frac(features.get("blob_area"), (x1 - x0) * (y1 - y0) * scale ** 2, source_h * scale)
    vector = feature_vector(features, (y0 + y1) / 2 / source_h, area)
    t = record["timestamp_s"]
    meta = {"video": labels.video, "frame_id": record["frame_id"], "timestamp_s": t,
            "track_id": cand["track_id"], "zone": cand["zone"], "alarm": int(cand["alarm"]),
            "label": int(labels.is_positive(t)), "label_source": "auto", "thumb": "",
            "_box": cand["box"]}
    return {**meta, **{name: round(float(v), 6) for name, v in zip(FEATURE_NAMES, vector)}}


def save_thumbs(rows: list[dict[str, Any]], video_path: Path, out_dir: Path, margin: float) -> None:
    """Miniatury kandydatów (z marginesem) z ORYGINALNEGO filmu – do ręcznej korekty etykiet."""
    wanted: dict[int, list[dict]] = {}
    for row in rows:
        wanted.setdefault(row["frame_id"], []).append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    frame_id = 0
    while wanted and (ok := cap.grab()):
        if frame_id in wanted:
            _, frame = cap.retrieve()
            for row in wanted.pop(frame_id):
                row["thumb"] = _write_thumb(frame, row, out_dir, margin)
        frame_id += 1
    cap.release()


def _write_thumb(frame: Any, row: dict[str, Any], out_dir: Path, margin: float) -> str:
    x0, y0, x1, y1 = row["_box"]
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    h, w = frame.shape[:2]
    crop = frame[max(0, int(y0 - my)):min(h, int(y1 + my)), max(0, int(x0 - mx)):min(w, int(x1 + mx))]
    path = out_dir / f"f{row['frame_id']:06d}_t{row['track_id']}_l{row['label']}.jpg"
    cv2.imwrite(str(path), crop)
    return str(path)


def collect(run_dir: Path, labels_dir: Path, every: int, thumbs_dir: Path | None,
            margin: float) -> list[dict[str, Any]]:
    """Wszystkie wiersze jednego przebiegu (pusta lista, gdy brak debug.jsonl albo etykiet)."""
    if not (run_dir / "debug.jsonl").exists() or not (run_dir / "stats.json").exists():
        log.warning("Pomijam %s: brak debug.jsonl / stats.json", run_dir)
        return []
    video = Path(json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))["video"])
    labels_path = find_labels(video.name, labels_dir)
    if labels_path is None:
        log.warning("Pomijam %s: brak etykiet dla %s", run_dir.name, video.name)
        return []
    rows = list(candidate_rows(run_dir, load_labels(labels_path), every))
    if thumbs_dir is not None and rows:
        save_thumbs(rows, video, thumbs_dir / video.stem, margin)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META + FEATURE_NAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="katalogi przebiegów z outputs/ albo 'latest'")
    parser.add_argument("--every", type=int, default=1, help="co która klatka z kandydatami (mniej danych)")
    parser.add_argument("--thumbs", action="store_true", help="zapisz miniatury kandydatów")
    parser.add_argument("--margin", type=float, default=1.0, help="margines miniatury (x rozmiar ramki)")
    parser.add_argument("--out", type=Path, default=resolve_path("data/features"))
    args = parser.parse_args()
    runs = resolve_runs(args.runs, resolve_path(config["output"]["dir"]))
    thumbs = args.out / "thumbs" if args.thumbs else None
    labels_dir = resolve_path(config["paths"]["labels"])
    rows = [row for run in runs for row in collect(run, labels_dir, args.every, thumbs, args.margin)]
    if not rows:
        raise SystemExit("Brak kandydatów z etykietami – nic do zapisania.")
    path = write_csv(rows, args.out / f"features_{datetime.now():%Y%m%d-%H%M%S}.csv")
    positives = sum(r["label"] for r in rows)
    log.info("Zapisano %s: %d wierszy (%d z etykietą 1, %d z 0)", path, len(rows), positives, len(rows) - positives)


if __name__ == "__main__":
    main()
