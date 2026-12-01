"""Oznaczanie po kolei wszystkich filmów z videos/, które nie mają jeszcze labels/<film>.json.

Dla każdego otwiera narzędzie scripts/label_intervals.py (klawisze w jego opisie: s / e / c / q).
Po zamknięciu okna przechodzi do następnego filmu. Ctrl+C w terminalu = koniec.

  python scripts/label_queue.py               # wszystkie nieoznaczone
  python scripts/label_queue.py --list        # tylko pokaż, co jest do oznaczenia
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402
from src.eval.labels import find_labels  # noqa: E402

log = logging.getLogger("label_queue")
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


def unlabeled_videos(videos_dir: Path, labels_dir: Path) -> list[Path]:
    """Filmy bezpośrednio w videos/ (bez podkatalogów: uploads/, variants/) bez oznaczeń."""
    videos = sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    return [v for v in videos if v.name != "synthetic.mp4" and find_labels(v, labels_dir) is None]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    todo = unlabeled_videos(resolve_path("videos"), resolve_path("labels"))
    log.info("Do oznaczenia: %d film(ów)%s", len(todo), "".join(f"\n  {v.name}" for v in todo))
    if args.list:
        return
    for i, video in enumerate(todo, 1):
        log.info("\n[%d/%d] %s  (s = start migania, e = koniec, c = kategoria, q = zapisz i dalej)",
                 i, len(todo), video.name)
        subprocess.run([sys.executable, str(resolve_path("scripts/label_intervals.py")), str(video)], check=False)
    log.info("Gotowe. Negatywy do treningu: python scripts/extract_frames.py")


if __name__ == "__main__":
    main()
