"""Podgląd treningu na żywo: pasek epok, czas na epokę, szacowany koniec, najlepszy mAP.

Czyta runs/<model>/<przebieg>/results.csv (Ultralytics dopisuje wiersz po każdej epoce)
i args.yaml (liczba epok, patience). Działa w osobnym oknie terminala – scripts/retrain.sh
otwiera je sam na Macu.

  python scripts/train_progress.py                        # najnowszy przebieg (vehicle lub lightbar)
  python scripts/train_progress.py --model lightbar
  python scripts/train_progress.py --wait-new             # czekaj na przebieg, który dopiero ruszy
  python scripts/train_progress.py --run runs/vehicle/20261201-144122
Wyjście: Ctrl+C (trening działa dalej, to tylko podgląd).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402

MODELS = ("vehicle", "lightbar")
REFRESH_S = 5.0
BAR_WIDTH = 40
STALE_S = 600          # brak nowej epoki tak długo (po zakończeniu) = przebieg uznany za zakończony


@dataclass
class Progress:
    """Stan przebiegu odczytany z results.csv i args.yaml."""
    run: Path
    epochs: int
    patience: int
    done: int
    elapsed_s: float           # suma czasu ukończonych epok (kolumna `time`)
    last_update: float         # mtime results.csv
    best_epoch: int
    best_map50: float
    best_map50_95: float
    last_map50: float


def find_runs(models: list[str], since: float = 0.0) -> list[Path]:
    """Przebiegi (katalogi z args.yaml) utworzone po `since`, od najnowszego."""
    runs = [d for m in models for d in resolve_path(f"runs/{m}").glob("*") if (d / "args.yaml").exists()]
    return sorted((d for d in runs if d.stat().st_mtime >= since), key=lambda d: d.stat().st_mtime, reverse=True)


def read_rows(path: Path) -> list[dict[str, float]]:
    """Wiersze results.csv (nagłówki bez spacji, wartości jako float)."""
    if not path.exists():
        return []
    with path.open() as f:
        return [{k.strip(): float(v) for k, v in row.items() if v.strip()} for row in csv.DictReader(f)]


def fitness(row: dict[str, float]) -> float:
    """To samo kryterium „best.pt” co Ultralytics: 0.1·mAP50 + 0.9·mAP50-95."""
    return 0.1 * row.get("metrics/mAP50(B)", 0.0) + 0.9 * row.get("metrics/mAP50-95(B)", 0.0)


def read_progress(run: Path) -> Progress:
    """Zbiera stan przebiegu."""
    args = yaml.safe_load((run / "args.yaml").read_text())
    rows, csv_path = read_rows(run / "results.csv"), run / "results.csv"
    best = max(rows, key=fitness) if rows else {}
    return Progress(
        run=run, epochs=int(args["epochs"]), patience=int(args.get("patience") or 0), done=len(rows),
        elapsed_s=rows[-1].get("time", 0.0) if rows else 0.0,
        last_update=csv_path.stat().st_mtime if csv_path.exists() else (run / "args.yaml").stat().st_mtime,
        best_epoch=int(best.get("epoch", 0)), best_map50=best.get("metrics/mAP50(B)", 0.0),
        best_map50_95=best.get("metrics/mAP50-95(B)", 0.0),
        last_map50=rows[-1].get("metrics/mAP50(B)", 0.0) if rows else 0.0)


def bar(fraction: float) -> str:
    filled = int(round(BAR_WIDTH * min(max(fraction, 0.0), 1.0)))
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def fmt(seconds: float) -> str:
    return str(timedelta(seconds=int(max(seconds, 0))))


def finished(p: Progress) -> str | None:
    """Powód zakończenia albo None, gdy trening trwa."""
    if p.done >= p.epochs:
        return "wszystkie epoki"
    if p.patience and p.done and p.done - p.best_epoch >= p.patience:
        return f"early stopping (brak poprawy od {p.patience} epok)"
    if p.done and time.time() - p.last_update > STALE_S:
        return "brak nowych epok od 10 min – przebieg przerwany albo zakończony"
    return None


def render(p: Progress, reason: str | None = None) -> str:
    """Tekst ekranu podglądu; po zakończeniu (reason) bez szacowania czasu."""
    per_epoch = p.elapsed_s / p.done if p.done else 0.0
    in_epoch = min(time.time() - p.last_update, per_epoch) if per_epoch and not reason else 0.0
    fraction = 1.0 if reason else (p.done + (in_epoch / per_epoch if per_epoch else 0.0)) / p.epochs
    left = max(p.epochs - p.done, 0) * per_epoch - in_epoch
    lines = [f"Trening: {p.run.parent.name} / {p.run.name}", "",
             f"  [{bar(fraction)}] {100 * fraction:5.1f}%   epoka {p.done}/{p.epochs}"]
    if not p.done:
        lines.append("  pierwsza epoka w toku – czas pojawi się po jej zakończeniu…")
        return "\n".join(lines)
    if reason:
        return "\n".join(lines + [f"  czas: {fmt(p.elapsed_s)} ({per_epoch:.0f} s/epokę)",
                                   f"  najlepsza epoka {p.best_epoch}: mAP50 {p.best_map50:.3f}, "
                                   f"mAP50-95 {p.best_map50_95:.3f}",
                                   f"\n  ZAKOŃCZONE: {reason}.  Wagi: {p.run / 'weights' / 'best.pt'}"])
    eta = datetime.now() + timedelta(seconds=left)
    stop_at = p.best_epoch + p.patience
    lines += [f"  czas: {fmt(p.elapsed_s + in_epoch)} minęło, {per_epoch:.0f} s/epokę",
              f"  zostało: ~{fmt(left)}  (koniec ok. {eta:%H:%M})",
              f"  najlepsza epoka {p.best_epoch}: mAP50 {p.best_map50:.3f}, mAP50-95 {p.best_map50_95:.3f}"
              f"   (ostatnia: mAP50 {p.last_map50:.3f})"]
    if p.patience and stop_at < p.epochs:
        lines.append(f"  early stopping: jeśli brak poprawy, koniec po epoce {stop_at} "
                     f"(~{fmt((stop_at - p.done) * per_epoch - in_epoch)})")
    return "\n".join(lines)


def wait_for_run(models: list[str], since: float) -> Path:
    """Czeka, aż pojawi się nowy przebieg (trening dopiero startuje)."""
    print(f"Czekam na start treningu ({', '.join(models)})…  Ctrl+C = wyjście")
    while not (runs := find_runs(models, since)):
        time.sleep(REFRESH_S)
    return runs[0]


def watch(run: Path, follow_models: list[str] | None) -> None:
    """Odświeża ekran co REFRESH_S; przy --wait-new przechodzi do kolejnego przebiegu (np. lightbar po vehicle)."""
    while True:
        p = read_progress(run)
        reason = finished(p)
        print("\033[2J\033[H" + render(p, reason), flush=True)
        if reason:
            newer = find_runs(follow_models, run.stat().st_mtime + 1) if follow_models else []
            if not follow_models:
                return
            if newer:
                run = newer[0]
                continue
        time.sleep(REFRESH_S)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--run", type=Path, default=None, help="konkretny przebieg (katalog w runs/)")
    parser.add_argument("--wait-new", action="store_true", help="czekaj na przebieg, który dopiero się zacznie")
    args = parser.parse_args()
    models = list(MODELS) if args.model == "all" else [args.model]
    try:
        if args.run:
            watch(args.run, None)
        elif args.wait_new:
            watch(wait_for_run(models, time.time() - 5), models)
        elif runs := find_runs(models):
            watch(runs[0], None)
        else:
            print("Brak przebiegów w runs/ – użyj --wait-new albo uruchom trening.")
    except KeyboardInterrupt:
        print("\nKoniec podglądu (trening działa dalej).")


if __name__ == "__main__":
    main()
