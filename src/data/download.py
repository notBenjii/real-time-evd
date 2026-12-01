"""Pobieranie zbiorów z Roboflow Universe (format YOLOv11) wg data/class_map.yaml – tylko na Macu.

Klucz API w pliku .env (NIE w gicie):  ROBOFLOW_API_KEY=...

  python -m src.data.download --info               # wersje + DOKŁADNE nazwy klas każdego źródła
  python -m src.data.download --source rakans_emergency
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
    """Dla każdego źródła: dostępne wersje, liczba zdjęć i nazwy klas."""
    for name, cfg in sources.items():
        rb = cfg["roboflow"]
        try:
            project = rf.workspace(rb["workspace"]).project(rb["project"])
            for version in project.versions():
                classes = sorted((getattr(version, "classes", None) or {}).keys()) or "?"
                log.info("%-24s v%-3s zdjęć=%-6s klasy=%s", name, version.version,
                         getattr(version, "images", "?"), classes)
        except Exception as exc:  # noqa: BLE001 – raport dla wszystkich źródeł, nie przerywamy
            log.error("%-24s BŁĄD: %s", name, exc)


def download_source(rf: Any, name: str, cfg: dict[str, Any]) -> Path:
    """Pobiera jedną wersję zbioru do datasets/raw/<name>/."""
    rb = cfg["roboflow"]
    if rb.get("version") is None:
        raise SystemExit(f"{name}: version: null w class_map.yaml – najpierw ustal wersję (--info)")
    target = resolve_path(RAW_DIR) / name
    version = rf.workspace(rb["workspace"]).project(rb["project"]).version(rb["version"])
    version.download("yolov11", location=str(target), overwrite=True)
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
    names = [args.source] if args.source else [n for n, c in sources.items() if not c.get("exclude")]
    for name in names:
        download_source(rf, name, sources[name])
    from scripts.check_labels import check_sources   # raport: zdjęcia i ramki per źródło i klasa
    check_sources(load_class_map())


if __name__ == "__main__":
    main()
