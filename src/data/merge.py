"""Scalanie przemapowanych źródeł w zbiór jednego modelu: datasets/<model>/{train,val,test}.

- źródła `split: train`: podzbiory Roboflow train+test -> train, `valid` -> val (merge.val_from);
  `val_from: null` w źródle = wszystko do train (np. gdy podział Roboflow przecieka – klatki z tych
  samych nagrań); `holdout: {val: 0.15, test: 0.1}` = stała część zdjęć (hash nazwy) na val/test,
- źródła `split: test`: wszystko -> test (nigdy w treningu),
- złe ramki z audytu (data/bad_boxes/<źródło>.txt) usuwane:
    `split/stem#N` -> usuń N-tą ramkę (licząc od 0),   `split/stem` -> usuń całe zdjęcie,
  merge.bad_box_policy: drop_image = każda zła ramka usuwa całe zdjęcie (bezpieczniej, gdy
  ramka była zła, ale obiekt to prawdziwy pojazd z kogutem – nie zostanie nieoznaczony),
- oversampling wg domeny (merge.oversample, np. dashcam x3) – kopie jako dowiązania twarde.
Nazwy plików: <źródło>__<podzbiór>__<stem>; ID ramki w audycie: <podzbiór>/<stem>#<nr>.

Uruchom: python -m src.data.merge --model vehicle   (potem: python scripts/dedup.py --model vehicle)
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.config import resolve_path
from src.data.remap import REMAPPED_DIR, image_for, load_class_map

log = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def load_bad_boxes(source: str, bad_dir: str | Path = "data/bad_boxes") -> tuple[set[str], set[str]]:
    """(ID złych ramek „split/stem#N”, ID całych zdjęć „split/stem”) z data/bad_boxes/<źródło>.txt."""
    path = resolve_path(bad_dir) / f"{source}.txt"
    boxes, images = set(), set()
    if path.exists():
        for line in path.read_text().splitlines():
            entry = line.split("//")[0].strip()          # komentarz po //
            if entry:
                (boxes if "#" in entry else images).add(entry)
    return boxes, images


def target_split(source_cfg: dict[str, Any], subset: str, val_from: str | None, stem: str) -> str:
    """Do którego podzbioru naszego zbioru trafia zdjęcie (podzbiór Roboflow / holdout / test)."""
    if source_cfg["split"] == "test":
        return "test"
    holdout = source_cfg.get("holdout")
    if holdout:
        bucket = int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF   # stałe, powtarzalne
        if bucket < holdout.get("test", 0.0):
            return "test"
        return "val" if bucket < holdout.get("test", 0.0) + holdout.get("val", 0.0) else "train"
    val_from = source_cfg.get("val_from", val_from)
    return "val" if val_from is not None and subset == val_from else "train"


def filter_boxes(lines: list[str], image_id: str, bad_boxes: set[str], policy: str) -> list[str] | None:
    """Usuwa złe ramki; None = usuń całe zdjęcie."""
    bad = {i for i in range(len(lines)) if f"{image_id}#{i}" in bad_boxes}
    if bad and policy == "drop_image":
        return None
    return [line for i, line in enumerate(lines) if i not in bad]


def link_or_copy(src: Path, dst: Path) -> None:
    """Dowiązanie twarde (bez zajmowania miejsca), a gdy się nie da – kopia."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def merge_source(source: str, cfg: dict[str, Any], merge_cfg: dict[str, Any], out: Path,
                 remapped_root: str | Path = REMAPPED_DIR, bad_dir: str | Path = "data/bad_boxes") -> Counter:
    """Dodaje jedno źródło do zbioru modelu."""
    root = resolve_path(remapped_root) / source
    if not root.exists():
        raise SystemExit(f"Brak {root} – najpierw: python -m src.data.download --source {source} "
                         f"i python -m src.data.remap --source {source}")
    bad_boxes, bad_images = load_bad_boxes(source, bad_dir)
    repeats = cfg.get("oversample", merge_cfg["oversample"].get(cfg["domain"], 1)) if cfg["split"] == "train" else 1
    stats = Counter()
    for label_file in sorted(root.glob("*/labels/*.txt")):
        subset, image = label_file.parent.parent.name, image_for(label_file)
        image_id = f"{subset}/{label_file.stem}"
        lines = label_file.read_text().splitlines()
        kept = None if image_id in bad_images else filter_boxes(lines, image_id, bad_boxes,
                                                                merge_cfg["bad_box_policy"])
        if image is None or kept is None:
            stats["zdjęcia_usunięte_audyt"] += 1
            continue
        split = target_split(cfg, subset, merge_cfg["val_from"], label_file.stem)
        reps = repeats if split == "train" else 1
        for r in range(reps):
            name = f"{source}__{subset}__{label_file.stem}" + (f"__r{r}" if r else "")
            link_or_copy(image, out / split / "images" / (name + image.suffix.lower()))
            (out / split / "labels" / (name + ".txt")).write_text("\n".join(kept) + ("\n" if kept else ""))
        stats[f"{split}_zdjęcia"] += reps
        stats["ramki_usunięte_audyt"] += len(lines) - len(kept)
    return stats


def merge_model(model: str, class_map: dict[str, Any], out_root: str | Path = "datasets",
                remapped_root: str | Path = REMAPPED_DIR, bad_dir: str | Path = "data/bad_boxes") -> Path:
    """Buduje datasets/<model>/ z wszystkich źródeł tego modelu + data.yaml."""
    out = resolve_path(out_root) / model
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    for source, cfg in class_map["sources"].items():
        if cfg["model"] == model and not cfg.get("exclude"):
            if cfg.get("local") and not (resolve_path(remapped_root) / source).exists():
                log.info("%s: brak danych lokalnych – pomijam (scripts/extract_frames.py)", source)
                continue
            stats = merge_source(source, cfg, class_map["merge"], out, remapped_root, bad_dir)
            log.info("%s: %s", source, dict(stats))
    names = {int(k): v for k, v in class_map["models"][model].items()}
    data = {"path": str(out), "train": "train/images", "val": "val/images", "test": "test/images", "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    log.info("Zbiór %s gotowy: %s", model, out / "data.yaml")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["vehicle", "lightbar"])
    args = parser.parse_args()
    merge_model(args.model, load_class_map())


if __name__ == "__main__":
    main()
