"""Klatki z oznaczonych filmów BEZ koguta -> negatywy do treningu (zdjęcia z pustymi etykietami).

Modele uczone tylko na pojazdach uprzywilejowanych nie znają zwykłych aut i mylą je z karetkami.
Negatywy z kamer samochodowych uczą je, czego NIE wykrywać (zaparkowane czerwone auta,
reklamy LED, sygnalizacja…).

Bierzemy tylko filmy z kategorią negative / hard_negative_dashcam (całe nagranie bez koguta).
Z filmów positive NIE bierzemy klatek: poza przedziałami migania pojazd z wyłączonym kogutem nadal
jest siren_vehicle – pusta etykieta uczyłaby model źle.

Wynik: datasets/raw/video_negatives/train/(images|labels)/<film>__t<sekunda>.jpg (+ puste .txt)
oraz wpis filmów w labels/split.yaml -> train (film użyty w treningu NIE może być w teście).

  python scripts/extract_frames.py                         # wszystkie oznaczone filmy bez koguta
  python scripts/extract_frames.py --videos videos/a.mp4 --every-s 0.5
Potem: python -m src.data.remap && python -m src.data.merge --model vehicle (i lightbar) -> trening.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import find_labels, load_labels  # noqa: E402
from src.pipeline.video_io import VideoReader  # noqa: E402

log = logging.getLogger("extract_frames")
NEGATIVE_CATEGORIES = ("negative", "hard_negative_dashcam")
OUT_DIR = "datasets/raw/video_negatives"
SPLIT_FILE = "labels/split.yaml"


def load_split(path: Path) -> dict[str, list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"train": list((data or {}).get("train") or []), "test": list((data or {}).get("test") or [])}


def negative_videos(videos_dir: Path, labels_dir: Path) -> list[Path]:
    """Oznaczone filmy z kategorią bez koguta."""
    result = []
    for video in sorted(videos_dir.glob("*.mp4")):
        label_path = find_labels(video, labels_dir)
        if label_path is not None and load_labels(label_path).category in NEGATIVE_CATEGORIES:
            result.append(video)
    return result


def extract(video: Path, out: Path, every_s: float, video_cfg: dict) -> int:
    """Zapisuje klatkę co `every_s` sekund (rozdzielczość robocza) z pustą etykietą."""
    reader, next_t, count = VideoReader(video, video_cfg), 0.0, 0
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for _, t, frame in reader:
        if t + 1e-6 < next_t:
            continue
        name = f"{video.stem}__t{t:07.2f}".replace(".", "_")
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / f"{name}.txt").write_text("")
        next_t, count = t + every_s, count + 1
    reader.close()
    return count


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="*", type=Path, help="domyślnie: oznaczone filmy bez koguta")
    parser.add_argument("--every-s", type=float, default=1.0, help="co ile sekund klatka")
    parser.add_argument("--force", action="store_true", help="pozwól użyć filmu z listy test (NIE zalecane)")
    args = parser.parse_args()
    split_path = resolve_path(SPLIT_FILE)
    split = load_split(split_path)
    videos = args.videos or negative_videos(resolve_path("videos"), resolve_path("labels"))
    out, video_cfg = resolve_path(OUT_DIR), load_config()["video"]
    for video in videos:
        if video.name in split["test"] and not args.force:
            log.warning("POMIJAM %s – jest na liście test w %s (film testowy nie może trafić do treningu)",
                        video.name, SPLIT_FILE)
            continue
        log.info("%s: %d klatek", video.name, extract(video, out / "train", args.every_s, video_cfg))
        if video.name not in split["train"]:
            split["train"].append(video.name)
    (out / "data.yaml").write_text("names: []\n")
    split_path.write_text(yaml.safe_dump(split, allow_unicode=True), encoding="utf-8")
    log.info("Zapisano %s i %s. Dalej: remap -> merge -> trening (README).", out, SPLIT_FILE)


if __name__ == "__main__":
    main()
