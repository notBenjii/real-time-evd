"""Trening modelu jednoklasowego (Mac, device="mps"): vehicle albo lightbar.

Przed treningiem automatycznie:
- dedup (scripts/dedup.py) – usuwa z test/val zdjęcia prawie identyczne z train,
- dla lightbar: przebudowa zbioru wycinków ROI (src/data/make_roi_dataset.py).

  python -m src.train.train --model vehicle --trial      # 3 epoki + pomiar czasu epoki
  python -m src.train.train --model vehicle
  python -m src.train.train --model lightbar --weights runs/lightbar/<przebieg>/weights/best.pt   # dotrenowanie

Parametry: config.yaml -> train. Potem eksport: python -m src.train.export --model <model>
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path

log = logging.getLogger(__name__)


def prepare_data(model: str, config: dict[str, Any]) -> Path:
    """Dedup + (dla lightbar) wycinki ROI. Zwraca ścieżkę do data.yaml."""
    from scripts.dedup import dedup_dataset
    from src.data.make_roi_dataset import make_roi_dataset
    from src.data.remap import load_class_map

    cfg = config["train"][model]
    source = resolve_path(cfg.get("source_data") or Path(cfg["data"]).parent)
    if not (source / "data.yaml").exists():
        raise SystemExit(f"Brak {source}/data.yaml – najpierw: python -m src.data.merge --model {model}")
    dedup_dataset(source, load_class_map()["merge"]["dedup_max_distance"])
    if model == "lightbar":
        make_roi_dataset(source, resolve_path(cfg["data"]).parent, config)
    return resolve_path(cfg["data"])


def train(model: str, config: dict[str, Any], trial: bool, weights: str | None) -> Path:
    """Trening Ultralytics; zwraca ścieżkę do best.pt."""
    from ultralytics import YOLO   # tylko trening – runtime nie importuje ultralytics

    cfg, common = config["train"][model], dict(config["train"]["common"])
    data = prepare_data(model, config)
    if trial:
        common["epochs"] = config["train"]["trial_epochs"]
    name = ("trial_" if trial else "") + datetime.now().strftime("%Y%m%d-%H%M%S")
    start = time.perf_counter()
    yolo = YOLO(str(resolve_path(weights or cfg["weights"])))
    yolo.train(data=str(data), imgsz=cfg["imgsz"], device=config["train"]["device"],
               project=str(resolve_path(cfg["project"])), name=name, exist_ok=True, **common)
    report_time(time.perf_counter() - start, common["epochs"], config["train"]["common"]["epochs"])
    best = resolve_path(cfg["project"]) / name / "weights" / "best.pt"
    log.info("Najlepsze wagi: %s\nEksport: python -m src.train.export --model %s --weights %s", best, model, best)
    return best


def report_time(seconds: float, epochs: int, full_epochs: int) -> None:
    per_epoch = seconds / max(epochs, 1)
    log.info("Czas: %.0f s (%.0f s/epokę) -> pełny trening %d epok ≈ %.0f min",
             seconds, per_epoch, full_epochs, per_epoch * full_epochs / 60)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["vehicle", "lightbar"])
    parser.add_argument("--trial", action="store_true", help="próbny przebieg (train.trial_epochs)")
    parser.add_argument("--weights", default=None, help="wagi startowe (domyślnie z configu)")
    args = parser.parse_args()
    train(args.model, load_config(), args.trial, args.weights)


if __name__ == "__main__":
    main()
