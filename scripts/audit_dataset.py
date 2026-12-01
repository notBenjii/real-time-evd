"""Audyt etykiet: siatki 10x10 miniatur ramek z ID i pytaniem kontrolnym.

Złe ID wpisz do data/bad_boxes/<źródło>.txt (jedno na linię; `split/stem#N` = ramka,
`split/stem` = całe zdjęcie; komentarz po //). src.data.merge je usunie.

  python scripts/audit_dataset.py --source night_vehicles                 # nasze klasy (po remap)
  python scripts/audit_dataset.py --source night_vehicles --raw-class Emer  # klasa źródłowa (przed remap)

Wynik: outputs/audit/<źródło>/<klasa>_NNN.jpg
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402
from src.data.remap import (RAW_DIR, REMAPPED_DIR, image_for, load_class_map, read_source_names,  # noqa: E402
                            target_classes)

log = logging.getLogger("audit")
TILE, GRID, HEADER, PAD = 160, 10, 70, 0.15
QUESTIONS = {"siren_vehicle": "Czy na pojezdzie WIDAC kogut/belke? NIE -> ID do data/bad_boxes/",
             "lightbar": "Czy to kogut/belka (wlaczony LUB wylaczony)? NIE -> ID do data/bad_boxes/"}


def collect_boxes(root: Path, class_ids: set[int]) -> list[tuple[str, Path, list[float]]]:
    """Wszystkie ramki wybranych klas: (ID „split/stem#N”, zdjęcie, [cx, cy, w, h] znormalizowane)."""
    boxes = []
    for label_file in sorted(root.glob("*/labels/*.txt")):
        image = image_for(label_file)
        for n, line in enumerate(label_file.read_text().splitlines()):
            parts = line.split()
            if image is not None and parts and int(parts[0]) in class_ids:
                boxes.append((f"{label_file.parent.parent.name}/{label_file.stem}#{n}", image,
                              [float(v) for v in parts[1:5]]))
    return boxes


def tile(image: np.ndarray, box: list[float], box_id: str) -> np.ndarray:
    """Miniatura ramki z marginesem kontekstu i podpisanym ID."""
    h, w = image.shape[:2]
    cx, cy, bw, bh = box[0] * w, box[1] * h, box[2] * w * (1 + 2 * PAD), box[3] * h * (1 + 2 * PAD)
    x0, y0 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
    crop = image[y0:max(y0 + 1, int(cy + bh / 2)), x0:max(x0 + 1, int(cx + bw / 2))]
    scale = (TILE - 20) / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    out = np.full((TILE, TILE, 3), 40, np.uint8)
    out[:crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(out, box_id[-24:], (2, TILE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
    return out


def page(tiles: list[np.ndarray], title: str, question: str) -> np.ndarray:
    """Siatka 10x10 + nagłówek z pytaniem kontrolnym."""
    canvas = np.full((HEADER + GRID * TILE, GRID * TILE, 3), 20, np.uint8)
    cv2.putText(canvas, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(canvas, question, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1)
    for i, t in enumerate(tiles):
        r, c = divmod(i, GRID)
        canvas[HEADER + r * TILE:HEADER + (r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
    return canvas


def audit(root: Path, class_ids: dict[int, str], out_dir: Path, source: str) -> int:
    """Zapisuje strony audytu dla każdej klasy; zwraca liczbę ramek."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for cid, cname in class_ids.items():
        boxes = collect_boxes(root, {cid})
        by_image = defaultdict(list)
        for box_id, image, box in boxes:
            by_image[image].append((box_id, box))
        tiles = [tile(img, box, box_id) for path, items in by_image.items()
                 if (img := cv2.imread(str(path))) is not None for box_id, box in items]
        pages = (len(tiles) + GRID * GRID - 1) // (GRID * GRID)
        for p in range(pages):
            title = f"{source} | {cname} | ramek {len(tiles)}, zdjec {len(by_image)} | strona {p + 1}/{pages}"
            chunk = tiles[p * GRID * GRID:(p + 1) * GRID * GRID]
            cv2.imwrite(str(out_dir / f"{cname.replace(' ', '_')}_{p + 1:03d}.jpg"),
                        page(chunk, title, QUESTIONS.get(cname, "Czy etykieta jest poprawna?")))
        log.info("%s/%s: %d ramek, %d stron -> %s", source, cname, len(tiles), pages, out_dir)
        total += len(tiles)
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--raw-class", help="audyt klasy ŹRÓDŁOWEJ w datasets/raw (np. Emer)")
    args = parser.parse_args()
    class_map = load_class_map()
    out = resolve_path("outputs/audit") / args.source
    if args.raw_class:
        root = resolve_path(RAW_DIR) / args.source
        ids = {i: n for i, n in read_source_names(root).items() if n == args.raw_class}
        if not ids:
            parser.error(f"Brak klasy '{args.raw_class}' w {root}/data.yaml")
    else:
        root = resolve_path(REMAPPED_DIR) / args.source
        ids = target_classes(class_map, class_map["sources"][args.source])
    audit(root, ids, out, args.source)


if __name__ == "__main__":
    main()
