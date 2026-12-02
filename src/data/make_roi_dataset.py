"""Zbiór wycinków pod model koguta (lightbar_model działa TYLKO na wycinkach ROI).

Dla każdej ramki koguta symulujemy to, co zobaczy runtime:
1. „migająca plama” = losowy fragment koguta (skala blob_scale, przesunięcie shift_frac),
2. wycinek = plama rozszerzona tak samo jak w runtime (detector.models.lightbar_model.roi,
   z min_roi_fraction wysokości zdjęcia),
3. etykiety = wszystkie koguty widoczne w wycinku w >= min_visible (przycięte do wycinka).
Do tego wycinki negatywne (tło bez kogutów).

Uruchom: python -m src.data.make_roi_dataset     (datasets/lightbar -> datasets/lightbar_roi)
"""
from __future__ import annotations

import argparse
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.config import load_config, resolve_path
from src.data.remap import IMAGE_SUFFIXES
from src.inference.vehicle_detector import roi_around
from src.types import Box

log = logging.getLogger(__name__)


def read_boxes(label_file: Path, w: int, h: int) -> list[Box]:
    """Etykiety YOLO (znormalizowane) -> ramki w pikselach."""
    boxes = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if parts:
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            boxes.append(Box.from_center(cx * w, cy * h, bw * w, bh * h))
    return boxes


def fake_blob(box: Box, rng: random.Random, p: dict[str, Any]) -> Box:
    """Losowa „migająca plama” w obrębie koguta (jak z części A)."""
    scale = rng.uniform(*p["blob_scale"])
    w, h = box.width * scale, box.height * max(scale, 0.5)
    cx = box.center[0] + rng.uniform(-p["shift_frac"], p["shift_frac"]) * box.width
    cy = box.center[1] + rng.uniform(-p["shift_frac"], p["shift_frac"]) * box.height
    return Box.from_center(cx, cy, w, h)


def labels_in_crop(boxes: list[Box], crop: Box, min_visible: float) -> list[str]:
    """Koguty widoczne w wycinku -> linie YOLO względem wycinka."""
    lines = []
    for box in boxes:
        visible = box.intersection(crop)
        if box.area > 0 and visible / box.area >= min_visible:
            b = Box(max(box.x_min, crop.x_min), max(box.y_min, crop.y_min),
                    min(box.x_max, crop.x_max), min(box.y_max, crop.y_max)).shift(-crop.x_min, -crop.y_min)
            cx, cy = b.center
            lines.append(f"0 {cx / crop.width:.6f} {cy / crop.height:.6f} "
                         f"{b.width / crop.width:.6f} {b.height / crop.height:.6f}")
    return lines


def negative_crop(boxes: list[Box], w: int, h: int, size: float, rng: random.Random) -> Box | None:
    """Losowy wycinek tła (bez żadnego koguta); None, gdy się nie da."""
    for _ in range(20):
        x, y = rng.uniform(0, max(1, w - size)), rng.uniform(0, max(1, h - size))
        crop = Box(x, y, min(w, x + size), min(h, y + size))
        if all(b.intersection(crop) == 0 for b in boxes):
            return crop
    return None


def crops_for_image(boxes: list[Box], w: int, h: int, roi_cfg: dict[str, Any], p: dict[str, Any],
                    rng: random.Random) -> list[tuple[Box, list[str]]]:
    """Wycinki pozytywne (po crops_per_box na koguta) + negatywne."""
    result = []
    for box in boxes:
        for _ in range(p["crops_per_box"]):
            crop = roi_around(fake_blob(box, rng, p), roi_cfg, w, h)
            if crop.width >= 2 and crop.height >= 2:
                result.append((crop, labels_in_crop(boxes, crop, p["min_visible"])))
    size = roi_cfg["min_roi_fraction"] * h * 2
    for _ in range(p["negatives_per_image"]):
        if (crop := negative_crop(boxes, w, h, size, rng)) is not None:
            result.append((crop, []))
    return result


def add_mined(src: Path, dst: Path, prefix: str, repeat: int = 1) -> int:
    """Gotowe wycinki z filmów (scripts/mine_negatives.py, scripts/mine_positives.py) -> trening.

    Etykieta z src/labels/<nazwa>.txt, a gdy jej nie ma – pusta (= negatyw). `repeat` > 1 powiela
    wycinki (mało ich wobec tysięcy wycinków z Roboflow, a to dokładnie nasza dziedzina: dashcam)."""
    images = sorted(src.glob("images/*.jpg")) if src.exists() else []
    for image in images:
        label = src / "labels" / f"{image.stem}.txt"
        text = label.read_text() if label.exists() else ""
        for r in range(repeat):
            name = f"{prefix}{r}__{image.stem}" if repeat > 1 else f"{prefix}__{image.stem}"
            shutil.copy2(image, dst / "images" / f"{name}.jpg")
            (dst / "labels" / f"{name}.txt").write_text(text)
    if images:
        log.info("Wycinki z filmów (%s): %d x%d -> %s", prefix, len(images), repeat, dst)
    return len(images) * repeat


def add_video_positives(src: Path, dst: Path, p: dict[str, Any], counts: dict[str, int]) -> dict[str, int]:
    """Koguty z naszych filmów (scripts/mine_positives.py): train (powielone) i val (całe filmy, których
    model nie widzi). Dodatkowo dst/val_dashcam – sama walidacja z filmów (scripts/val_dashcam.py)."""
    result = dict(counts)
    result["train"] += add_mined(src / "train", dst / "train", "vidpos", p.get("video_positives_repeat", 1))
    result["val"] += add_mined(src / "val", dst / "val", "vidpos")
    for sub in ("images", "labels"):
        (dst / "val_dashcam" / sub).mkdir(parents=True, exist_ok=True)
    result["val_dashcam"] = add_mined(src / "val", dst / "val_dashcam", "vidpos")
    return result


def make_roi_dataset(src: Path, dst: Path, config: dict[str, Any]) -> dict[str, int]:
    """Buduje dst/{train,val,test} z wycinków; zwraca liczbę wycinków per podzbiór."""
    p = config["train"]["lightbar"]["roi_dataset"]
    rng, roi_cfg = random.Random(p["seed"]), config["detector"]["models"]["lightbar_model"]["roi"]
    if dst.exists():
        shutil.rmtree(dst)
    counts = {}
    for split in ("train", "val", "test"):
        (dst / split / "images").mkdir(parents=True)
        (dst / split / "labels").mkdir(parents=True)
        counts[split] = 0
        for image_path in sorted((src / split / "images").glob("*")):
            label = src / split / "labels" / (image_path.stem + ".txt")
            image = cv2.imread(str(image_path)) if image_path.suffix.lower() in IMAGE_SUFFIXES else None
            if image is None or not label.exists():
                continue
            h, w = image.shape[:2]
            for i, (crop, lines) in enumerate(crops_for_image(read_boxes(label, w, h), w, h, roi_cfg, p, rng)):
                x0, y0, x1, y1 = crop.to_int()
                name = f"{image_path.stem}__roi{i}"
                cv2.imwrite(str(dst / split / "images" / f"{name}.jpg"), image[y0:y1, x0:x1])
                (dst / split / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                counts[split] += 1
    if p.get("hard_negatives"):
        counts["train"] += add_mined(resolve_path(p["hard_negatives"]), dst / "train", "hardneg")
    if p.get("video_positives"):
        counts.update(add_video_positives(resolve_path(p["video_positives"]), dst, p, counts))
    data = {"path": str(dst), "train": "train/images", "val": "val/images", "test": "test/images",
            "names": {0: "lightbar"}}
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    log.info("Wycinki ROI: %s -> %s", counts, dst)
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    config = load_config()
    lb = config["train"]["lightbar"]
    make_roi_dataset(resolve_path(lb["source_data"]), resolve_path(lb["data"]).parent, config)


if __name__ == "__main__":
    main()
