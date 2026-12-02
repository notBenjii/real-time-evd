"""Strojenie progów na OZNACZONYCH nagraniach: siatka parametrów -> F1, fałszywe alarmy, TTAL, FPS.

Dla każdej kombinacji wartości z `config.yaml -> tuning.grid` (np. feature_classifier.low/high,
temporal.on_delay_s) uruchamia pipeline na każdym nagraniu z etykietami (labels/<film>.json),
liczy KPI (src/eval/metrics.py) i wybiera najlepszą kombinację: najwyższe F1 przy spełnionych
ograniczeniach `tuning.max_*` (fałszywe alarmy, TTAL, przegapione przedziały).

  python scripts/tune_thresholds.py                            # wszystkie oznaczone filmy z videos/
  python scripts/tune_thresholds.py videos/a.mp4 videos/b.mp4
  python scripts/tune_thresholds.py --set "feature_classifier.low=[0.25,0.35]" --max-frames 600

Wynik: outputs/tuning_<czas>/results.json, table.txt i best.yaml (gotowe nadpisania do config.yaml
albo do `run_video.py --set`). Bez zapisu wideo; FPS w tabeli = FPS analizy (bez kodowania wideo).
Kombinacje z low >= high są pomijane.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_video import read_rows  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import find_labels, load_labels  # noqa: E402
from src.eval.metrics import aggregate, evaluate_run  # noqa: E402

log = logging.getLogger("tune_thresholds")
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi")


def combinations(grid: dict[str, list]) -> list[dict[str, Any]]:
    """Iloczyn kartezjański siatki; bez kombinacji z feature_classifier.low >= high."""
    keys = list(grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    low, high = "feature_classifier.low", "feature_classifier.high"
    return [c for c in combos if not (low in c and high in c and c[low] >= c[high])]


def labeled_videos(paths: list[Path], labels_dir: Path) -> list[tuple[Path, Path]]:
    """(film, etykiety) – tylko filmy, które mają labels/<film>.json albo .csv."""
    pairs = [(p, find_labels(p.name, labels_dir)) for p in paths]
    for video, labels in pairs:
        if labels is None:
            log.warning("Pomijam %s: brak etykiet w %s", video.name, labels_dir)
    return [(v, lab) for v, lab in pairs if lab is not None]


def evaluate_combo(combo: dict[str, Any], videos: list[tuple[Path, Path]], config: dict, out: Path,
                   max_frames: int | None, run) -> dict[str, Any]:
    """Pipeline na każdym filmie z nadpisaniami `combo` -> KPI zbiorcze dla kombinacji."""
    # Tryb powtarzalny: bez niego różnice między kombinacjami mieszają się z szumem zależnym od obciążenia
    overrides = {**combo, "output.write_video": False, "output.debug_jsonl": False,
                 "full_frame.async_inference": False, "deterministic": True}
    per_video = []
    for video, labels_path in videos:
        summary = run(video, config, overrides=overrides, output_dir=out / video.stem, max_frames=max_frames)
        per_video.append(evaluate_run(read_rows(summary.jsonl_path), load_labels(labels_path), summary.stats))
    return {"params": combo, **aggregate(per_video), "videos": per_video}


def meets_constraints(result: dict[str, Any], tuning: dict[str, Any]) -> bool:
    """Czy kombinacja spełnia ograniczenia z config.yaml -> tuning.max_* (None = bez ograniczenia)."""
    checks = [("max_false_alarm_rate", result.get("false_alarm_rate")),
              ("max_false_episodes", result.get("false_episodes")),
              ("max_ttal_ms", result.get("ttal_mean_ms")),
              ("max_missed_intervals", result.get("missed_intervals"))]
    return all(tuning.get(key) is None or (value is not None and value <= tuning[key]) for key, value in checks)


def rank(results: list[dict[str, Any]], tuning: dict[str, Any]) -> list[dict[str, Any]]:
    """Najpierw spełniające ograniczenia, potem wg F1 (malejąco), potem krótszy TTAL."""
    for r in results:
        r["ok"] = meets_constraints(r, tuning)
    return sorted(results, key=lambda r: (not r["ok"], -(r["f1"] or 0.0), r.get("ttal_mean_ms") or 1e9))


def format_table(ranked: list[dict[str, Any]]) -> str:
    """Tabela tekstowa: parametry, F1, odsetek fałszywych alarmów, fałszywe epizody, TTAL, FPS."""
    keys = list(ranked[0]["params"]) if ranked else []
    header = " ".join(f"{k.split('.')[-1]:>11}" for k in keys) + \
        f" {'ok':>3} {'F1':>6} {'FA%':>6} {'FPep':>5} {'TTAL ms':>8} {'pomin.':>6} {'FPS':>7}"
    lines = [header, "-" * len(header)]
    for r in ranked:
        fa = "-" if r["false_alarm_rate"] is None else f"{100 * r['false_alarm_rate']:.2f}"
        ttal = "-" if r.get("ttal_mean_ms") is None else f"{r['ttal_mean_ms']:.0f}"
        f1 = "-" if r["f1"] is None else f"{r['f1']:.3f}"
        lines.append(" ".join(f"{r['params'][k]!s:>11}" for k in keys) +
                     f" {'tak' if r['ok'] else 'nie':>3} {f1:>6} {fa:>6} {r['false_episodes']:>5} {ttal:>8} "
                     f"{r['missed_intervals']:>6} {r['fps_pipeline'] or 0:>7.1f}")
    return "\n".join(lines)


def save(ranked: list[dict[str, Any]], out: Path) -> None:
    """results.json (wszystko), table.txt, best.yaml (nadpisania najlepszej kombinacji)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "table.txt").write_text(format_table(ranked) + "\n", encoding="utf-8")
    best = ranked[0]
    note = "spełnia ograniczenia" if best["ok"] else "UWAGA: żadna kombinacja nie spełnia ograniczeń"
    (out / "best.yaml").write_text(f"# {note}; F1={best['f1']}, TTAL={best.get('ttal_mean_ms')} ms\n" +
                                   yaml.safe_dump(best["params"], allow_unicode=True), encoding="utf-8")


def parse_grid_overrides(pairs: list[str]) -> dict[str, list]:
    """--set klucz=[wartości] nadpisuje (albo dodaje) wymiar siatki."""
    grid = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        parsed = yaml.safe_load(value)
        grid[key] = parsed if isinstance(parsed, list) else [parsed]
    return grid


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    from src.pipeline.run_video import process_video   # import tutaj: testy podmieniają `run`
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*", type=Path, help="domyślnie: wszystkie filmy z videos/")
    parser.add_argument("--set", action="append", default=[], metavar="KLUCZ=[WARTOŚCI]")
    parser.add_argument("--max-frames", type=int, default=None, help="szybki test na początku filmów")
    args = parser.parse_args()
    paths = args.videos or sorted(p for p in resolve_path(config["paths"]["videos"]).iterdir()
                                  if p.suffix.lower() in VIDEO_SUFFIXES)
    videos = labeled_videos(paths, resolve_path(config["paths"]["labels"]))
    if not videos:
        raise SystemExit("Brak oznaczonych nagrań (labels/<film>.json) – nie ma czego stroić.")
    grid = {**config["tuning"]["grid"], **parse_grid_overrides(args.set)}
    combos = combinations(grid)
    out = resolve_path(config["output"]["dir"]) / f"tuning_{datetime.now():%Y%m%d-%H%M%S}"
    log.info("%d kombinacji x %d filmów = %d przebiegów", len(combos), len(videos), len(combos) * len(videos))
    results = []
    for i, combo in enumerate(combos, 1):
        results.append(evaluate_combo(combo, videos, config, out / f"combo_{i:03d}", args.max_frames,
                                      process_video))
        log.info("[%d/%d] %s -> F1=%s", i, len(combos), combo, results[-1]["f1"])
    ranked = rank(results, config["tuning"])
    save(ranked, out)
    print(format_table(ranked))   # tabela to wynik skryptu
    log.info("Najlepsze: %s -> %s/best.yaml", ranked[0]["params"], out)


if __name__ == "__main__":
    main()
