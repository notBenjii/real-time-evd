"""Liczby na slajdy w jednym pliku: modele, szybkość, jakość, fałszywe alarmy/godz., lejek kaskady.

Zbiera to, co już policzyły inne skrypty (nic nie liczy od nowa poza zdarzeniami alarmowymi):
  - runs/<model>/<przebieg>/results.csv        – metryki treningu (najlepsza epoka)
  - outputs/benchmarks/devices_*.json          – FPS samych sieci na CPU/GPU/NPU (benchmark_devices.py)
  - outputs/benchmarks/pipeline_*.json         – FPS całego pipeline'u w wariantach (benchmark_pipeline.py)
  - outputs/all_<czas>/<film>/                 – przebieg wszystkich filmów (run_all.sh / check_quality.sh):
      stats.json (FPS, lejek), eval.json (KPI, gdy film ma oznaczenia), frames.jsonl (alarmy), config_used.yaml

  python scripts/presentation_stats.py                       # najnowszy outputs/all_*
  python scripts/presentation_stats.py outputs/all_20261201-163221
Wynik: outputs/presentation/stats_<czas>.md (tabele do slajdów) i .json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.review_alarms import alarm_events, load_rows  # noqa: E402
from src.config import resolve_path  # noqa: E402

log = logging.getLogger("presentation_stats")
NEGATIVE = ("negative", "hard_negative_dashcam")


# --------------------------------------------------------------------------- zbieranie
def latest(pattern: str) -> Path | None:
    found = sorted(resolve_path("outputs").glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def model_metrics() -> list[dict[str, Any]]:
    """Najlepsza epoka (mAP50 na walidacji) najnowszego treningu każdego modelu."""
    rows = []
    for model in ("vehicle", "lightbar"):
        runs = sorted((p for p in resolve_path("runs").glob(f"{model}/2*") if (p / "results.csv").exists()),
                      key=lambda p: p.stat().st_mtime)
        if not runs:
            continue
        with (runs[-1] / "results.csv").open() as f:
            epochs = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        best = max(epochs, key=lambda r: float(r["metrics/mAP50(B)"]))
        rows.append({"model": model, "run": runs[-1].name, "epochs": len(epochs), "best_epoch": int(float(best["epoch"])),
                     "map50": float(best["metrics/mAP50(B)"]), "map50_95": float(best["metrics/mAP50-95(B)"]),
                     "precision": float(best["metrics/precision(B)"]), "recall": float(best["metrics/recall(B)"])})
    return rows


def device_benchmarks() -> list[dict[str, Any]]:
    path = latest("benchmarks/devices_*.json")
    return json.loads(path.read_text()) if path else []


def pipeline_benchmarks() -> dict[str, Any]:
    path = latest("benchmarks/pipeline_*.json")
    return json.loads(path.read_text()) if path else {}


def run_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "stats.json").exists())


def run_config(run: Path) -> dict[str, Any]:
    """Najważniejsze ustawienia przebiegu (z config_used.yaml)."""
    cfg = yaml.safe_load((run / "config_used.yaml").read_text(encoding="utf-8"))
    models = cfg["detector"]["models"]
    return {"beacon_source": cfg["beacon"]["source"].split(":")[-1],
            "vehicle_model": models["vehicle_model"]["model_xml"],
            "lightbar_model": models["lightbar_model"]["model_xml"] if models["lightbar_model"].get("enabled") else None,
            "require_lightbar": cfg["cascade"]["require_lightbar"], "on_delay_s": cfg["temporal"]["on_delay_s"],
            "devices": sorted({m["device"] for m in models.values() if m.get("enabled", True)})}


def video_rows(runs: list[Path]) -> list[dict[str, Any]]:
    """Wiersz na film: czas nagrania, FPS, KPI (gdy są oznaczenia), zdarzenia alarmowe."""
    rows = []
    for run in runs:
        stats = json.loads((run / "stats.json").read_text(encoding="utf-8"))
        frames = load_rows(run)
        minutes = (frames[-1]["timestamp_s"] / 60) if frames else 0.0
        ev = json.loads((run / "eval.json").read_text()) if (run / "eval.json").exists() else None
        rows.append({"video": Path(stats["video"]).name, "minutes": round(minutes, 1),
                     "fps": stats["fps_pipeline"], "funnel": stats.get("funnel", {}),
                     "yolo_runs": stats.get("yolo_roi_runs", 0) + stats.get("funnel", {}).get("0c_detekcje_pelnoklatkowe", 0),
                     "events": len(alarm_events(frames, gap_s=2.0)),
                     "category": ev["category"] if ev else None, "eval": ev})
    return rows


# --------------------------------------------------------------------------- liczenie
def false_alarms_per_hour(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Na filmach bez koguta (oznaczonych jako negatywy) każde zdarzenie alarmowe = fałszywy alarm."""
    neg = [r for r in rows if r["category"] in NEGATIVE]
    hours = sum(r["minutes"] for r in neg) / 60
    events = sum(r["events"] for r in neg)
    return {"videos": len(neg), "hours": round(hours, 2), "events": events,
            "per_hour": round(events / hours, 1) if hours else None}


def funnel_total(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Lejek kaskady zsumowany po filmach + „przed / po” w klatkach + faktyczne uruchomienia YOLO."""
    total = Counter()
    for r in rows:
        total.update(r["funnel"])
    yolo_runs = sum(r.get("yolo_runs", 0) for r in rows)
    frames = total.get("0_klatki", 0)
    with_candidates = frames - total.get("0_klatki_bez_kandydatow", 0)
    return {"counts": dict(sorted(total.items())), "frames": frames,
            "frames_with_part_a_candidates_pct": round(100 * with_candidates / frames, 2) if frames else None,
            "frames_with_alarm_pct": round(100 * total.get("6_klatki_z_alarmem", 0) / frames, 2) if frames else None,
            "yolo_runs_per_frame": round(yolo_runs / frames, 3) if frames else None}


def kpi_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Zbiorczo dla filmów z kogutem (czułość, F1, czas do alarmu) i bez (fałszywe klatki)."""
    pos = [r["eval"] for r in rows if r["eval"] and r["category"] == "positive"]
    neg = [r["eval"] for r in rows if r["eval"] and r["category"] in NEGATIVE]
    ttal = [t for e in pos for t in e.get("ttal_ms") or [] if t is not None]
    tp = sum(e["confusion"]["tp"] for e in pos + neg)
    fp = sum(e["confusion"]["fp"] for e in pos + neg)
    fn = sum(e["confusion"]["fn"] for e in pos + neg)
    tn = sum(e["confusion"]["tn"] for e in pos + neg)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"positive_videos": len(pos), "negative_videos": len(neg), "precision": precision, "recall": recall,
            "f1": f1, "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
            "ttal_ms_median": sorted(ttal)[len(ttal) // 2] if ttal else None}


# --------------------------------------------------------------------------- Markdown
def fmt(value: Any, digits: int = 2, pct: bool = False) -> str:
    if value is None:
        return "–"
    return f"{100 * value:.{digits - 1}f}%" if pct else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def md_models(models: list[dict]) -> list[str]:
    lines = ["## Modele (walidacja, najlepsza epoka)", "", "| model | mAP50 | mAP50-95 | precyzja | czułość | epoka |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {m['model']} | {m['map50']:.3f} | {m['map50_95']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
              f"{m['best_epoch']}/{m['epochs']} |" for m in models]
    return lines + [""]


def md_speed(devices: list[dict], pipeline: dict, rows: list[dict]) -> list[str]:
    lines = ["## Szybkość", "", "**Same sieci** (`benchmark_devices.py`):", "",
             "| model | wariant | wejście | urządzenie | FPS | ms |", "|---|---|---|---|---|---|"]
    lines += [f"| {d['model']} | {d['variant']} | {d['imgsz']} | {d['device']} | {d['fps']} | {d['ms']} |" for d in devices]
    if pipeline:
        lines += ["", f"**Cały pipeline** (`benchmark_pipeline.py`, {pipeline['meta'].get('date', '')}):", "",
                  "| wariant | FPS (mediana) |", "|---|---|"]
        lines += [f"| {name} | {r['fps_median']:.1f} |" for name, r in pipeline["results"].items()]
    fps = [r["fps"] for r in rows if r["fps"]]
    if fps:
        lines += ["", f"**Przebieg wszystkich filmów:** FPS całego pipeline'u (od dekodowania do zapisu) "
                      f"min {min(fps):.0f} / mediana {sorted(fps)[len(fps) // 2]:.0f} / max {max(fps):.0f}"]
    return lines + [""]


def md_quality(kpi: dict, fa: dict, rows: list[dict]) -> list[str]:
    lines = ["## Jakość", "",
             f"- Filmy z kogutem: {kpi['positive_videos']}, bez koguta: {kpi['negative_videos']} (oznaczone w `labels/`)",
             f"- Precyzja {fmt(kpi['precision'], 3)}, czułość {fmt(kpi['recall'], 3)}, F1 {fmt(kpi['f1'], 3)} (na klatkach)",
             f"- Fałszywe alarmy: {fmt(kpi['false_alarm_rate'], 2, pct=True)} klatek bez koguta",
             f"- Czas od pierwszego błysku do alarmu (mediana): "
             f"{'–' if kpi['ttal_ms_median'] is None else round(kpi['ttal_ms_median'])} ms",
             f"- **Fałszywe alarmy na godzinę jazdy:** {fmt(fa['per_hour'], 1)} "
             f"({fa['events']} zdarzeń w {fa['hours']} h nagrań bez koguta, {fa['videos']} filmów)", "",
             "| film | kategoria | minut | FPS | zdarzenia alarmu | F1 | fałszywe klatki |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["eval"] or {}
        lines.append(f"| {r['video'][:28]} | {r['category'] or 'bez oznaczeń'} | {r['minutes']} | {r['fps']:.0f} | "
                     f"{r['events']} | {fmt(e.get('f1'), 3)} | {fmt(e.get('false_alarm_rate'), 2, pct=True)} |")
    return lines + [""]


def md_funnel(funnel: dict) -> list[str]:
    lines = ["## Kaskada: przed i po", "",
             f"- Klatki, w których część A zgłosiła kandydata: **{fmt(funnel['frames_with_part_a_candidates_pct'])}%**",
             f"- Klatki z alarmem po kaskadzie: **{fmt(funnel['frames_with_alarm_pct'])}%**",
             f"- Faktycznych uruchomień YOLO na klatkę (średnio): {fmt(funnel['yolo_runs_per_frame'], 3)} "
             f"(wycinki ROI + pełne klatki; wynik dla toru jest pamiętany przez verify_interval_s)", "",
             "| etap (kandydaci; `3_weryfikacja_YOLO` liczy też wyniki z pamięci) | liczba |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in funnel["counts"].items()]
    return lines + [""]


# --------------------------------------------------------------------------- main
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("all_dir", nargs="?", type=Path, help="outputs/all_<czas> (domyślnie najnowszy)")
    args = parser.parse_args()
    root = args.all_dir or latest("all_*")
    if root is None:
        sys.exit("Brak outputs/all_* – najpierw: bash scripts/check_quality.sh")
    runs = run_dirs(root)
    rows = video_rows(runs)
    report = {"date": f"{datetime.now():%Y-%m-%d %H:%M}", "source": str(root.name),
              "config": run_config(runs[0]) if runs else {}, "models": model_metrics(),
              "devices": device_benchmarks(), "pipeline": pipeline_benchmarks(), "kpi": kpi_summary(rows),
              "false_alarms_per_hour": false_alarms_per_hour(rows), "funnel": funnel_total(rows),
              "videos": [{k: v for k, v in r.items() if k not in ("eval", "funnel")} for r in rows]}
    md = [f"# Liczby na prezentację ({report['date']}, przebieg {root.name})", "",
          f"Konfiguracja: `{json.dumps(report['config'], ensure_ascii=False)}`", ""]
    md += md_models(report["models"]) + md_speed(report["devices"], report["pipeline"], rows)
    md += md_quality(report["kpi"], report["false_alarms_per_hour"], rows) + md_funnel(report["funnel"])
    out = resolve_path("outputs/presentation")
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    (out / f"stats_{stamp}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / f"stats_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    log.info("Zapisano %s/stats_%s.md i .json", out, stamp)


if __name__ == "__main__":
    main()
