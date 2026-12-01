"""KPI na oznaczonych nagraniach: F1, fałszywe alarmy, TTAL, FPS.

Dla każdego przebiegu (katalog outputs/<film>_<czas>/ z frames.jsonl i stats.json) szuka etykiet
labels/<film>.json (albo .csv), liczy metryki (src/eval/metrics.py), zapisuje eval.json w katalogu
przebiegu i drukuje tabelę: każdy film, każda kategoria (positive / negative /
hard_negative_dashcam), grupy wg rozdzielczości i FPS nagrania, RAZEM.

Uruchom:
  python scripts/eval_video.py latest                       # najnowszy przebieg
  python scripts/eval_video.py outputs/film_20261201-120000 outputs/inny_...
  python scripts/eval_video.py outputs/* --json outputs/eval_summary.json
  python scripts/eval_video.py latest --tolerance-s 0.2     # ignoruj klatki ±0.2 s od granic przedziałów
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import find_labels, load_labels  # noqa: E402
from src.eval.metrics import aggregate, evaluate_run  # noqa: E402

log = logging.getLogger(__name__)


def read_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    """Linie frames.jsonl posortowane po frame_id."""
    with jsonl_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda r: r["frame_id"])


def evaluate_dir(run_dir: Path, labels_dir: Path, tolerance_s: float) -> dict[str, Any] | None:
    """KPI jednego przebiegu; None, gdy brak plików albo etykiet."""
    jsonl, stats_path = run_dir / "frames.jsonl", run_dir / "stats.json"
    if not jsonl.exists() or not stats_path.exists():
        log.warning("Pomijam %s: brak frames.jsonl lub stats.json", run_dir)
        return None
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    labels_path = find_labels(stats["video"], labels_dir)
    if labels_path is None:
        log.warning("Pomijam %s: brak etykiet %s/%s.json (oznacz: scripts/label_intervals.py)",
                    run_dir.name, labels_dir, Path(stats["video"]).stem)
        return None
    result = evaluate_run(read_rows(jsonl), load_labels(labels_path), stats, tolerance_s)
    result["run"] = run_dir.name
    (run_dir / "eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def group_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wiersze zbiorcze: wg kategorii, wg rozdzielczości i FPS nagrania, RAZEM."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        groups[f"[kategoria] {r['category']}"].append(r)
        resolution = "x".join(map(str, r["source_resolution"])) if r.get("source_resolution") else "?"
        fps = f"{r['video_fps']:.0f}fps" if r.get("video_fps") else "?"
        groups[f"[nagranie] {resolution} {fps}"].append(r)
    rows = [aggregate(items, name) for name, items in sorted(groups.items())]
    return rows + [aggregate(results)]


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def format_table(rows: list[dict[str, Any]]) -> str:
    """Tabela tekstowa do terminala i do prezentacji."""
    header = f"{'film / grupa':42} {'kat.':10} {'P':>6} {'R':>6} {'F1':>6} {'FA%':>6} " \
             f"{'FP ep.':>6} {'TTAL ms':>14} {'pomin.':>6} {'FPS':>7}"
    lines = [header, "-" * len(header)]
    for r in rows:
        ttal = r.get("ttal_mean_ms") if "ttal_mean_ms" in r else _mean(r["ttal_ms"])
        fa = None if r["false_alarm_rate"] is None else 100 * r["false_alarm_rate"]
        lines.append(f"{r['video'][:42]:42} {r['category'][:10]:10} {_fmt(r['precision']):>6} "
                     f"{_fmt(r['recall']):>6} {_fmt(r['f1']):>6} {_fmt(fa, 2):>6} "
                     f"{r['false_episodes']:>6} {_fmt(ttal, 0):>14} "
                     f"{r['missed_intervals']}/{r['intervals']:<4} {_fmt(r['fps_pipeline'], 1):>7}")
    return "\n".join(lines)


def _mean(values: list[float | None]) -> float | None:
    hits = [v for v in values if v is not None]
    return sum(hits) / len(hits) if hits else None


def resolve_runs(args: list[str], output_dir: Path) -> list[Path]:
    """Ścieżki przebiegów; 'latest' = najnowszy katalog z frames.jsonl."""
    runs = []
    for arg in args:
        if arg == "latest":
            found = sorted(output_dir.glob("*/frames.jsonl"), key=lambda p: p.stat().st_mtime)
            if not found:
                raise SystemExit(f"Brak przebiegów w {output_dir}")
            runs.append(found[-1].parent)
        elif Path(arg).is_dir():
            runs.append(Path(arg))
    return runs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="katalogi przebiegów z outputs/ albo 'latest'")
    parser.add_argument("--labels", type=Path, default=resolve_path(config["paths"]["labels"]))
    parser.add_argument("--tolerance-s", type=float, default=config["evaluation"]["boundary_tolerance_s"])
    parser.add_argument("--json", type=Path, default=None, help="zapisz wszystkie wyniki do pliku")
    args = parser.parse_args()
    runs = resolve_runs(args.runs, resolve_path(config["output"]["dir"]))
    results = [r for r in (evaluate_dir(d, args.labels, args.tolerance_s) for d in runs) if r]
    if not results:
        raise SystemExit("Brak przebiegów z etykietami – nic do oceny.")
    rows = results + group_rows(results)
    print(format_table(rows))   # tabela to wynik skryptu, nie log
    if args.json:
        args.json.write_text(json.dumps({"runs": results, "groups": rows[len(results):]}, indent=2,
                                        ensure_ascii=False), encoding="utf-8")
        log.info("Zapisano %s", args.json)


if __name__ == "__main__":
    main()
