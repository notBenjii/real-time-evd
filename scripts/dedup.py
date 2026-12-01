"""Usuwa z TEST (i VAL) zdjęcia prawie identyczne ze zdjęciami TRAIN – także między źródłami.

Perceptual hash (pHash, imagehash) każdego zdjęcia; odległość Hamminga <= merge.dedup_max_distance
(data/class_map.yaml) = duplikat. Usuwamy zdjęcie i etykietę z test/val, nigdy z train.
Hashe są cache'owane (datasets/<model>/.phash_cache.json), więc ponowne uruchomienie jest szybkie.
Uruchamiany automatycznie przez src/train/train.py przed treningiem.

Uruchom: python scripts/dedup.py --model vehicle
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402
from src.data.remap import IMAGE_SUFFIXES, load_class_map  # noqa: E402

log = logging.getLogger("dedup")


def phash_int(path: Path) -> int:
    """64-bitowy pHash zdjęcia jako liczba."""
    import imagehash
    from PIL import Image

    with Image.open(path) as img:
        return int(str(imagehash.phash(img)), 16)


def hashes_for(images: list[Path], cache: dict[str, list]) -> np.ndarray:
    """Hashe (uint64) z cache'em po ścieżce i czasie modyfikacji."""
    values = []
    for path in images:
        key, mtime = str(path), path.stat().st_mtime
        if key not in cache or cache[key][0] != mtime:
            cache[key] = [mtime, phash_int(path)]
        values.append(cache[key][1])
    return np.array(values, dtype=np.uint64)


def min_distances(query: np.ndarray, reference: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Dla każdego hasha z `query`: najmniejsza odległość Hamminga do `reference`."""
    if len(reference) == 0:
        return np.full(len(query), 64)
    ref_bytes = reference.view(np.uint8).reshape(-1, 8)
    result = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk].view(np.uint8).reshape(-1, 1, 8)
        result[start:start + chunk] = np.unpackbits(q ^ ref_bytes[None], axis=-1).sum(axis=-1).min(axis=1)
    return result


def list_images(split_dir: Path) -> list[Path]:
    return sorted(p for p in (split_dir / "images").glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def dedup_dataset(root: Path, max_distance: int, splits: tuple[str, ...] = ("test", "val")) -> dict[str, int]:
    """Usuwa duplikaty TRAIN z podanych podzbiorów. Zwraca liczbę usuniętych per podzbiór."""
    cache_path = root / ".phash_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    train = hashes_for(list_images(root / "train"), cache)
    removed = {}
    for split in splits:
        images = list_images(root / split)
        duplicates = [p for p, d in zip(images, min_distances(hashes_for(images, cache), train)) if d <= max_distance]
        for image in duplicates:
            image.unlink()
            (root / split / "labels" / (image.stem + ".txt")).unlink(missing_ok=True)
            cache.pop(str(image), None)
        removed[split] = len(duplicates)
        log.info("%s/%s: usunięto %d z %d zdjęć (prawie identyczne z train)", root.name, split,
                 len(duplicates), len(images))
    cache_path.write_text(json.dumps(cache))
    return removed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["vehicle", "lightbar"])
    parser.add_argument("--root", type=Path, default=None, help="domyślnie datasets/<model>")
    args = parser.parse_args()
    root = args.root or resolve_path("datasets") / args.model
    dedup_dataset(root, load_class_map()["merge"]["dedup_max_distance"])


if __name__ == "__main__":
    main()
