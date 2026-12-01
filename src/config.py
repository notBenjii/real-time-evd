"""Wczytywanie config.yaml i przeliczanie sekund na klatki.

Jedyne miejsce, które czyta config – reszta kodu dostaje gotowy słownik.
"""
from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

log = logging.getLogger(__name__)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Wczytuje config.yaml; brak pliku = czytelny błąd."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracji: {path}. Skopiuj config.yaml z repozytorium.")
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    validate_classes(config["classes"])
    return config


def merge_overrides(config: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Zwraca kopię configu z nadpisanymi wartościami.

    Klucze z kropkami, np. {"cascade.veto_enabled": True, "detector.device": "GPU"}.
    Używane przez CLI i frontend, żeby nie modyfikować oryginału.
    """
    result = copy.deepcopy(config)
    for dotted_key, value in (overrides or {}).items():
        node = result
        *parents, last = dotted_key.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[last] = value
    return result


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Przelicza czas z configu na liczbę klatek danego filmu (zaokrąglenie w górę, min. 1)."""
    if fps <= 0:
        raise ValueError(f"Niepoprawny FPS filmu: {fps}")
    return max(1, math.ceil(seconds * fps - 1e-9))


def px(value: float, frame_height: int, reference_height: int = 1080) -> float:
    """Wartość w pikselach z configu (podana dla 1080p) -> piksele klatki o danej wysokości.

    Dzięki temu te same progi działają dla 360p i 1080p.
    """
    return value * frame_height / reference_height


def px_area(value: float, frame_height: int, reference_height: int = 1080) -> float:
    """Jak px(), ale dla pól powierzchni (skala w kwadracie)."""
    return value * (frame_height / reference_height) ** 2


def validate_classes(classes: dict[str, Any]) -> None:
    """Sprawdza, czy każda klasa użyta w rolach istnieje w `names`."""
    names = set(classes["names"].values())
    for role, members in classes["roles"].items():
        unknown = set(members or []) - names
        if unknown:
            log.warning("Rola '%s' zawiera klasy spoza classes.names: %s (zostaną zignorowane)",
                        role, sorted(unknown))


def resolve_path(path: str | Path) -> Path:
    """Ścieżki z configu są względem katalogu projektu."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    log.info("Sekcje configu: %s", list(cfg))
    log.info("on_delay_s=%.2f przy 30 FPS = %d klatek",
             cfg["temporal"]["on_delay_s"], seconds_to_frames(cfg["temporal"]["on_delay_s"], 30))
