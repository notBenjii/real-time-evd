"""Wersje filmów testowych w innych rozdzielczościach i FPS (do tabeli KPI wg jakości wideo).

Tworzy w videos/variants/: <film>_360p, _480p, _720p, _2160p (4K – powiększenie TYLKO do testu
wydajności) i _15fps. Wymaga systemowego ffmpeg (przygotowanie danych, nie runtime).

Uruchom: python scripts/make_test_variants.py videos/film1.mp4 [videos/film2.mp4 ...]
         python scripts/make_test_variants.py --all          # wszystkie *.mp4 z videos/
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("make_test_variants")

VARIANTS = {                     # nazwa -> filtr ffmpeg
    "360p": "scale=-2:360",
    "480p": "scale=-2:480",
    "720p": "scale=-2:720",
    "2160p": "scale=-2:2160:flags=lanczos",
    "15fps": "fps=15",
}


def make_variant(src: Path, name: str, vf: str, out_dir: Path) -> Path:
    """Jeden wariant; dźwięk kopiowany bez zmian (przyda się audio)."""
    out = out_dir / f"{src.stem}_{name}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-c:a", "copy", str(out)]
    subprocess.run(cmd, check=True)
    log.info("  %s", out)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true", help="wszystkie *.mp4 z videos/")
    parser.add_argument("--out", type=Path, default=Path("videos/variants"))
    parser.add_argument("--only", nargs="*", choices=list(VARIANTS), help="tylko wybrane warianty")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("brak ffmpeg (Mac: brew install ffmpeg, Ubuntu: sudo apt install ffmpeg)")
    videos = sorted(Path("videos").glob("*.mp4")) if args.all else args.videos
    args.out.mkdir(parents=True, exist_ok=True)
    for src in videos:
        log.info("%s:", src)
        for name in args.only or VARIANTS:
            make_variant(src, name, VARIANTS[name], args.out)


if __name__ == "__main__":
    main()
