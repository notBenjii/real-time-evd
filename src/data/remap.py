"""Przemapowanie etykiet YOLO ze zbioru źródłowego na klasę NASZEGO modelu wg data/class_map.yaml.

Zasady (patrz komentarz w class_map.yaml):
- `map`                   -> nowe id klasy modelu (vehicle albo lightbar),
- `drop` / `drop_others`  -> ramka usuwana (obiekt zostaje na zdjęciu jako tło),
- `drop_with_warning`     -> jak drop + ostrzeżenie z liczbą ramek (do audytu),
- `keep_only_images_with` -> zostają tylko zdjęcia z >= 1 ramką tych klas,
- klasa nieopisana        -> BŁĄD (żeby nic nie zniknęło po cichu).

Uruchom: python -m src.data.remap --source night_vehicles
         (domyślnie datasets/raw/<źródło> -> datasets/remapped/<źródło>)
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
RAW_DIR, REMAPPED_DIR = "datasets/raw", "datasets/remapped"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class UnmappedClassError(ValueError):
    """Klasa źródłowa nie jest opisana w class_map.yaml."""


def load_class_map(path: str | Path = CLASS_MAP_PATH) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def target_classes(class_map: dict[str, Any], source_cfg: dict[str, Any]) -> dict[int, str]:
    """Klasy modelu, do którego trafia źródło (np. {0: 'lightbar'})."""
    return {int(k): v for k, v in class_map["models"][source_cfg["model"]].items()}


def build_id_map(source_names: dict[int, str], source_cfg: dict[str, Any],
                 targets: dict[int, str]) -> dict[int, int | None]:
    """Id klasy źródłowej -> nasze id (None = usuń ramkę). Sprawdza kompletność opisu."""
    target_ids = {name: tid for tid, name in targets.items()}
    mapping = source_cfg.get("map") or {}
    drop = set(source_cfg.get("drop") or []) | set(source_cfg.get("drop_with_warning") or [])
    unknown_targets = set(mapping.values()) - set(target_ids)
    if unknown_targets:
        raise ValueError(f"class_map: klasy {sorted(unknown_targets)} nie należą do modelu {sorted(target_ids)}")
    if not source_cfg.get("drop_others"):
        undescribed = [n for n in source_names.values() if n not in mapping and n not in drop]
        if undescribed:
            raise UnmappedClassError(f"Klasy bez opisu w class_map.yaml (dodaj do map/drop): {undescribed}")
    return {sid: (target_ids[mapping[name]] if name in mapping else None) for sid, name in source_names.items()}


def polygon_to_box(coords: list[str]) -> list[str]:
    """Wielokąt (segmentacja: x1 y1 x2 y2 ...) -> prostokąt YOLO (cx cy w h), wszystko znormalizowane."""
    xs, ys = [float(v) for v in coords[0::2]], [float(v) for v in coords[1::2]]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [f"{(x0 + x1) / 2:.6f}", f"{(y0 + y1) / 2:.6f}", f"{x1 - x0:.6f}", f"{y1 - y0:.6f}"]


def remap_lines(lines: list[str], id_map: dict[int, int | None]) -> tuple[list[str], Counter]:
    """Przemapowuje linie pliku etykiet YOLO; zwraca nowe linie i licznik (zachowane/usunięte).

    Niektóre zbiory mieszają ramki z wielokątami – wielokąty zamieniamy na ramki (model detekcji).
    """
    result, stats = [], Counter()
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        new_id = id_map[int(parts[0])]
        if new_id is None:
            stats[f"usunięte_{int(parts[0])}"] += 1
            continue
        coords = parts[1:] if len(parts) == 5 else polygon_to_box(parts[1:])
        result.append(" ".join([str(new_id), *coords]))
        stats[f"klasa_{new_id}"] += 1
    return result, stats


def read_source_names(dataset_dir: Path) -> dict[int, str]:
    """Nazwy klas z data.yaml zbioru Roboflow (lista albo słownik)."""
    with (dataset_dir / "data.yaml").open(encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def image_for(label_file: Path) -> Path | None:
    """Zdjęcie odpowiadające plikowi etykiet (split/labels/x.txt -> split/images/x.*)."""
    images_dir = label_file.parent.parent / "images"
    return next((p for p in images_dir.glob(label_file.stem + ".*") if p.suffix.lower() in IMAGE_SUFFIXES), None)


def keep_image(lines: list[str], source_cfg: dict[str, Any], targets: dict[int, str]) -> bool:
    """keep_only_images_with: zdjęcie zostaje tylko, gdy ma ramkę wymaganej klasy."""
    required = source_cfg.get("keep_only_images_with")
    if not required:
        return True
    wanted = {str(tid) for tid, name in targets.items() if name in required}
    return any(line.split()[0] in wanted for line in lines)


def remap_dataset(dataset_dir: Path, source: str, out_dir: Path, class_map: dict[str, Any]) -> Counter:
    """Przemapowanie całego źródła (wszystkie podzbiory: train/valid/test). Zwraca statystyki."""
    cfg = class_map["sources"][source]
    if cfg.get("exclude"):
        log.info("%s: exclude=true – pomijam", source)
        return Counter()
    names, targets = read_source_names(dataset_dir), target_classes(class_map, cfg)
    id_map, total = build_id_map(names, cfg, targets), Counter()
    subsets = cfg.get("use_subsets")
    for label_file in sorted(dataset_dir.glob("*/labels/*.txt")):
        if subsets and label_file.parent.parent.name not in subsets:
            continue
        lines, stats = remap_lines(label_file.read_text().splitlines(), id_map)
        image = image_for(label_file)
        if image is None or not keep_image(lines, cfg, targets):
            total["zdjęcia_pominięte"] += 1
            continue
        copy_pair(dataset_dir, out_dir, label_file, image, lines)
        total.update(stats)
        total["zdjęcia"] += 1
    warn_dropped(source, cfg, names, total)
    log.info("%s -> %s: %s", source, out_dir, readable(total, names, targets))
    return total


def copy_pair(src_root: Path, out_root: Path, label_file: Path, image: Path, lines: list[str]) -> None:
    """Zapisuje przemapowane etykiety i kopiuje zdjęcie z zachowaniem struktury katalogów."""
    target = out_root / label_file.relative_to(src_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + ("\n" if lines else ""))
    dest = out_root / image.relative_to(src_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, dest)


def warn_dropped(source: str, cfg: dict[str, Any], names: dict[int, str], stats: Counter) -> None:
    """Ostrzeżenie dla klas z drop_with_warning (do sprawdzenia w audycie)."""
    for sid, name in names.items():
        if name in (cfg.get("drop_with_warning") or []) and stats[f"usunięte_{sid}"]:
            log.warning("%s: usunięto %d ramek klasy '%s' – SPRAWDŹ w audycie (scripts/audit_dataset.py)",
                        source, stats[f"usunięte_{sid}"], name)


def readable(stats: Counter, names: dict[int, str], targets: dict[int, str]) -> dict[str, int]:
    """Statystyki z nazwami klas zamiast numerów."""
    out = {}
    for key, value in stats.items():
        if key.startswith("klasa_"):
            out[targets[int(key[6:])]] = value
        elif key.startswith("usunięte_"):
            out[f"usunięte:{names[int(key[9:])]}"] = value
        else:
            out[key] = value
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", help="nazwa źródła z data/class_map.yaml (domyślnie wszystkie pobrane)")
    args = parser.parse_args()
    class_map = load_class_map()
    sources = [args.source] if args.source else [
        s for s, c in class_map["sources"].items() if (resolve_path(RAW_DIR) / c.get("raw_from", s)).exists()]
    for source in sources:
        raw = class_map["sources"][source].get("raw_from", source)   # wspólne pobranie kilku źródeł
        remap_dataset(resolve_path(RAW_DIR) / raw, source, resolve_path(REMAPPED_DIR) / source, class_map)


if __name__ == "__main__":
    main()
