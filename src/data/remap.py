"""Przemapowanie etykiet YOLO ze zbioru źródłowego na nasze klasy wg data/class_map.yaml.

Zasady:
- klasa w `map`  -> nowe id naszej klasy,
- klasa w `drop` -> ramka usuwana (obiekt zostaje na zdjęciu jako tło),
- klasa nieopisana -> BŁĄD (żeby nic nie zniknęło po cichu).

Uruchom: python -m src.data.remap datasets/raw/<źródło> --source <nazwa_ze_class_map> --out datasets/remapped/<źródło>
"""
from __future__ import annotations

import argparse
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.config import resolve_path

log = logging.getLogger(__name__)
CLASS_MAP_PATH = "data/class_map.yaml"


class UnmappedClassError(ValueError):
    """Klasa źródłowa nie jest opisana w class_map.yaml."""


def load_class_map(path: str | Path = CLASS_MAP_PATH) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_id_map(source_names: dict[int, str], source_cfg: dict[str, Any],
                 target_classes: dict[int, str]) -> dict[int, int | None]:
    """Id klasy źródłowej -> nasze id (None = usuń ramkę). Sprawdza kompletność opisu."""
    target_ids = {name: tid for tid, name in target_classes.items()}
    mapping, drop = source_cfg.get("map") or {}, set(source_cfg.get("drop") or [])
    unknown_targets = set(mapping.values()) - set(target_ids)
    if unknown_targets:
        raise ValueError(f"class_map: nieznane klasy docelowe {sorted(unknown_targets)}")
    undescribed = [n for n in source_names.values() if n not in mapping and n not in drop]
    if undescribed:
        raise UnmappedClassError(f"Klasy bez opisu w class_map.yaml (dodaj do map albo drop): {undescribed}")
    return {sid: (target_ids[mapping[name]] if name in mapping else None) for sid, name in source_names.items()}


def remap_lines(lines: list[str], id_map: dict[int, int | None]) -> tuple[list[str], Counter]:
    """Przemapowuje linie pliku etykiet YOLO; zwraca nowe linie i licznik (zachowane/usunięte)."""
    result, stats = [], Counter()
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        new_id = id_map[int(parts[0])]
        if new_id is None:
            stats["usunięte"] += 1
            continue
        result.append(" ".join([str(new_id), *parts[1:]]))
        stats[f"klasa_{new_id}"] += 1
    return result, stats


def read_source_names(dataset_dir: Path) -> dict[int, str]:
    """Nazwy klas z data.yaml zbioru Roboflow (lista albo słownik)."""
    with (dataset_dir / "data.yaml").open(encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def remap_dataset(dataset_dir: Path, source: str, out_dir: Path, class_map: dict[str, Any]) -> Counter:
    """Kopiuje zdjęcia i zapisuje przemapowane etykiety (struktura split/images, split/labels)."""
    cfg = class_map["sources"][source]
    if cfg.get("exclude"):
        log.info("%s: exclude=true – pomijam", source)
        return Counter()
    id_map = build_id_map(read_source_names(dataset_dir), cfg, class_map["target_classes"])
    total = Counter()
    for label_file in sorted(dataset_dir.glob("*/labels/*.txt")):
        lines, stats = remap_lines(label_file.read_text().splitlines(), id_map)
        target = out_dir / label_file.relative_to(dataset_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""))
        total.update(stats)
    for image in dataset_dir.glob("*/images/*"):
        dest = out_dir / image.relative_to(dataset_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, dest)
    log.info("%s: %s", source, dict(total))
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--source", required=True, help="nazwa źródła z data/class_map.yaml")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    remap_dataset(args.dataset_dir, args.source, args.out, load_class_map())


if __name__ == "__main__":
    main()
