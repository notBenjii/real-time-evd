"""Pobieranie zbiorów z Roboflow Universe (format YOLOv11) wg data/class_map.yaml – tylko na Macu.

Klucz API w pliku .env (NIE w gicie):  ROBOFLOW_API_KEY=...

  python -m src.data.download --info               # wersje + DOKŁADNE nazwy klas każdego źródła
  python -m src.data.download --source night_vehicles
  python -m src.data.download --all                # wszystkie źródła z ustaloną wersją

Wynik: datasets/raw/<źródło>/ (train|valid|test)/(images|labels) + data.yaml
Dalej: remap -> audyt -> merge -> dedup -> check_labels (kolejność w docs/PLAN.md).
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from src.config import resolve_path
from src.data.remap import load_class_map

log = logging.getLogger(__name__)
RAW_DIR = "datasets/raw"


def roboflow_client() -> Any:
    """Klient Roboflow z kluczem z .env; czytelny błąd, gdy go brak."""
    from dotenv import load_dotenv
    from roboflow import Roboflow

    load_dotenv(resolve_path(".env"))
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Brak ROBOFLOW_API_KEY w pliku .env (klucz: roboflow.com -> Settings -> API Keys)")
    return Roboflow(api_key=key)


def print_info(rf: Any, sources: dict[str, Any]) -> None:
    """Dla każdego źródła: klasy z liczbą ramek, potem wersje (zdjęcia, podziały, preprocessing, augmentacja)."""
    for name, cfg in sources.items():
        rb = cfg["roboflow"]
        try:
            project = rf.workspace(rb["workspace"]).project(rb["project"])
            log.info("\n=== %s (%s/%s): %s zdjęć źródłowych %s", name, rb["workspace"], rb["project"],
                     project.images, project.splits)
            log.info("    klasy (ramki): %s", dict(sorted(project.classes.items(), key=lambda kv: -kv[1])))
            for version in sorted(project.versions(), key=lambda v: int(v.version), reverse=True):
                log.info("    v%-3s zdjęć=%-5s %s  prep=%s  aug=%s", version.version, version.images,
                         version.splits, short(version.preprocessing), short(version.augmentation))
        except Exception as exc:  # noqa: BLE001 – raport dla wszystkich źródeł, nie przerywamy
            log.error("%-24s BŁĄD: %s", name, exc)


def short(value: Any) -> str:
    """Zwięzły opis słownika preprocessingu/augmentacji Roboflow."""
    if not value:
        return "-"
    data = value if isinstance(value, dict) else {}
    return ",".join(data) if data else str(value)[:60]


def download_source(rf: Any, name: str, cfg: dict[str, Any]) -> Path:
    """Pobiera jedną wersję zbioru do datasets/raw/<name>/."""
    rb = cfg["roboflow"]
    if rb.get("version") is None:
        raise SystemExit(f"{name}: version: null w class_map.yaml – najpierw ustal wersję (--info)")
    target = resolve_path(RAW_DIR) / name
    version = rf.workspace(rb["workspace"]).project(rb["project"]).version(rb["version"])
    try:
        version.download("yolov11", location=str(target), overwrite=True)
    except Exception as exc:  # noqa: BLE001 – starsze zbiory: ten sam format pod nazwą yolov8
        log.warning("%s: eksport yolov11 niedostępny (%s) – pobieram yolov8 (ten sam format)", name, exc)
        version.download("yolov8", location=str(target), overwrite=True)
    log.info("%s v%s -> %s", name, rb["version"], target)
    return target


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--info", action="store_true")
    group.add_argument("--source")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    sources = load_class_map()["sources"]
    rf = roboflow_client()
    if args.info:
        print_info(rf, sources)
        return
    names = [args.source] if args.source else [n for n, c in sources.items()
                                               if not c.get("exclude") and not c.get("raw_from") and not c.get("local")]
    for name in names:
        download_source(rf, name, sources[name])
    from scripts.check_labels import check_sources   # raport: zdjęcia i ramki per źródło i klasa
    check_sources(load_class_map())


if __name__ == "__main__":
    main()
