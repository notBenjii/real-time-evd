"""Pobiera filmy z linków (YouTube i inne serwisy obsługiwane przez yt-dlp) do videos/.

Plik videos/links.txt – jeden film na linię, opcjonalnie krótka nazwa po spacji, # = komentarz:
    https://www.youtube.com/watch?v=XXXXXXXXXXX  karetka_noc_1
    https://www.youtube.com/watch?v=YYYYYYYYYYY               # nazwa = id filmu

Pobieramy MP4 najwyżej 1080p (wystarcza: pipeline i tak pracuje w ≤ 1080p). Już pobrane pomijamy.
Źródła zapisujemy w videos/sources.yaml (link, tytuł, autor, licencja) – używajcie tylko
materiałów, do których macie prawo (licencja / regulamin hackathonu).

  python scripts/fetch_videos.py                      # wszystkie z videos/links.txt
  python scripts/fetch_videos.py --links moje_linki.txt
Potem: python scripts/label_queue.py
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402

log = logging.getLogger("fetch_videos")
FORMAT = "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b"


def parse_links(path: Path) -> list[tuple[str, str | None]]:
    """(link, nazwa albo None) z pliku z linkami; komentarze i puste linie pomijane."""
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            url, _, name = line.partition(" ")
            result.append((url, safe_name(name.strip()) if name.strip() else None))
    return result


def safe_name(name: str) -> str:
    """Krótka nazwa pliku: litery, cyfry, _ i - (bez spacji – łatwo wpisać w terminalu)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:40] or "film"


def download(url: str, name: str | None, out_dir: Path) -> dict | None:
    """Pobiera jeden film; zwraca metadane do sources.yaml albo None przy błędzie."""
    import yt_dlp

    template = str(out_dir / (f"{name}.%(ext)s" if name else "%(id)s.%(ext)s"))
    options = {"format": FORMAT, "merge_output_format": "mp4", "outtmpl": template,
               "noplaylist": True, "quiet": True, "no_warnings": True, "overwrites": False}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:  # noqa: BLE001 – jeden zły link nie przerywa reszty
        log.error("BŁĄD %s: %s", url, str(exc).splitlines()[0])
        return None
    file = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    log.info("OK  %-40s %s (%sx%s, %.0f s)", file.name, info.get("title", "")[:50], info.get("width"),
             info.get("height"), info.get("duration") or 0)
    return {"file": file.name, "url": url, "title": info.get("title"), "uploader": info.get("uploader"),
            "license": info.get("license"), "duration_s": info.get("duration")}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--links", type=Path, default=resolve_path("videos/links.txt"))
    args = parser.parse_args()
    if not args.links.exists():
        args.links.write_text("# jeden link na linię, opcjonalnie nazwa po spacji, np.:\n"
                              "# https://www.youtube.com/watch?v=XXXXXXXXXXX  karetka_noc_1\n", encoding="utf-8")
        sys.exit(f"Utworzyłem {args.links} – wpisz w nim linki i uruchom ponownie.")
    out_dir, sources_path = resolve_path("videos"), resolve_path("videos/sources.yaml")
    sources = yaml.safe_load(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    sources = sources or {}
    done = {meta["url"] for meta in sources.values()}
    for url, name in parse_links(args.links):
        if url in done:
            log.info("już pobrany: %s", url)
            continue
        meta = download(url, name, out_dir)
        if meta:
            sources[meta.pop("file")] = meta
            sources_path.write_text(yaml.safe_dump(sources, allow_unicode=True, sort_keys=True), encoding="utf-8")
    log.info("Dalej: python scripts/label_queue.py")


if __name__ == "__main__":
    main()
