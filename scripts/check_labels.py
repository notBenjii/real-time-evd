"""Liczba zdjęć i ramek per źródło / podzbiór / klasa + ostrzeżenia.

  python scripts/check_labels.py                 # wszystkie źródła (datasets/raw i datasets/remapped)
  python scripts/check_labels.py --merged        # zbiory modeli datasets/vehicle, datasets/lightbar

Ostrzeżenia: źródło bez ani jednej ramki klasy swojego modelu; podejrzanie dużo zdjęć bez
ramek (poza negatywami); zbiór modelu bez val/test.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402
from src.data.remap import RAW_DIR, REMAPPED_DIR, load_class_map, read_source_names, target_classes  # noqa: E402

log = logging.getLogger("check_labels")
EMPTY_WARN_FRACTION = 0.3


def count(root: Path) -> dict[str, Counter]:
    """{podzbiór: Counter(zdjęcia, puste, klasa_<id>)}."""
    result: dict[str, Counter] = {}
    for label_file in root.glob("*/labels/*.txt"):
        stats = result.setdefault(label_file.parent.parent.name, Counter())
        lines = [line for line in label_file.read_text().splitlines() if line.strip()]
        stats["zdjęcia"] += 1
        stats["puste"] += not lines
        stats.update(f"klasa_{line.split()[0]}" for line in lines)
    return result


def report(name: str, stats: dict[str, Counter], names: dict[int, str]) -> list[str]:
    """Wypisuje tabelę dla jednego zbioru; zwraca ostrzeżenia."""
    warnings, totals = [], Counter()
    for split, c in sorted(stats.items()):
        totals.update(c)
        per_class = ", ".join(f"{names.get(int(k[6:]), k[6:])}={v}" for k, v in sorted(c.items())
                              if k.startswith("klasa_"))
        log.info("  %-24s %-6s zdjęć=%-6d puste=%-5d ramki: %s", name, split, c["zdjęcia"], c["puste"], per_class)
    for cid, cname in names.items():
        if totals[f"klasa_{cid}"] == 0:
            warnings.append(f"{name}: 0 ramek klasy '{cname}'")
    if totals["zdjęcia"] and totals["puste"] / totals["zdjęcia"] > EMPTY_WARN_FRACTION:
        warnings.append(f"{name}: {totals['puste']}/{totals['zdjęcia']} zdjęć bez ramek – nieoznaczone obiekty?")
    return warnings


def check_sources(class_map: dict) -> list[str]:
    warnings = []
    for source, cfg in class_map["sources"].items():
        raw, remapped = resolve_path(RAW_DIR) / cfg.get("raw_from", source), resolve_path(REMAPPED_DIR) / source
        if raw.exists():
            report(f"{source} (raw)", count(raw), read_source_names(raw))
        if remapped.exists():
            found = report(source, count(remapped), target_classes(class_map, cfg))
            warnings += [] if cfg.get("negatives") else found
        elif not raw.exists():
            log.info("  %-24s nie pobrane", source)
    return warnings


def check_merged(class_map: dict) -> list[str]:
    warnings = []
    for model, names in class_map["models"].items():
        root = resolve_path("datasets") / model
        if not root.exists():
            log.info("  %-24s brak (python -m src.data.merge --model %s)", model, model)
            continue
        stats = count(root)
        warnings += report(model, stats, {int(k): v for k, v in names.items()})
        train = stats.get("train", Counter())
        if train["zdjęcia"]:
            share = train["puste"] / train["zdjęcia"]
            log.info("  %-24s negatywy (zdjęcia bez ramek) w train: %.0f%% (cel 15–20%%)", model, 100 * share)
        warnings += [f"{model}: pusty podzbiór {s}" for s in ("train", "val", "test") if not stats.get(s)]
    return warnings


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", action="store_true")
    args = parser.parse_args()
    class_map = load_class_map()
    warnings = check_merged(class_map) if args.merged else check_sources(class_map)
    for w in warnings:
        log.warning("UWAGA: %s", w)
    return 1 if warnings else 0


if __name__ == "__main__":
    sys.exit(main())
