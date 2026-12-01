"""Trudne negatywy z FAŁSZYWYCH alarmów na filmach bez koguta (hard negative mining) – z przeglądem.

Modele uczyły się na zdjęciach z Roboflow, a ich negatywy były losowym tłem. Na nocnych nagraniach
z kamer samochodowych model koguta bierze za kogut kierunkowskazy, latarnie i reklamy. Tu bierzemy
dokładnie te miejsca, w których system zaalarmował na filmie oznaczonym jako negative.

Krok 1 – zbierz (z przebiegów scripts/run_all.sh z debug.jsonl):
  python scripts/mine_negatives.py collect outputs/all_<czas> [outputs/all_<czas2> ...]
  -> datasets/raw/hard_negatives/review/<film>__f<klatka>__c<k>.jpg  (wycinki jak w runtime)
     datasets/raw/hard_negatives/frames/<film>__f<klatka>.jpg        (całe klatki)
Krok 2 – przegląd: w Finderze USUŃ z review/ wycinki, na których jest PRAWDZIWY kogut
  (cała klatka z takim wycinkiem też odpada – może na niej być pojazd uprzywilejowany).
Krok 3 – zastosuj:
  python scripts/mine_negatives.py apply
  -> datasets/raw/video_negatives/train  (całe klatki, puste etykiety -> vehicle i lightbar przez remap/merge)
     datasets/raw/hard_negatives/lightbar_crops (wycinki -> make_roi_dataset dokłada je do treningu lightbar)
     labels/split.yaml -> train (te filmy nigdy w teście)
Potem: bash scripts/retrain.sh all --finetune
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.extract_frames import NEGATIVE_CATEGORIES, SPLIT_FILE, load_split  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import find_labels, load_labels  # noqa: E402
from src.inference.vehicle_detector import roi_around  # noqa: E402
from src.pipeline.video_io import VideoReader  # noqa: E402
from src.types import Box  # noqa: E402

log = logging.getLogger("mine_negatives")
WORK_DIR = "datasets/raw/hard_negatives"
VEHICLE_OUT = "datasets/raw/video_negatives/train"
LIGHTBAR_OUT = "datasets/raw/hard_negatives/lightbar_crops"


def is_negative_film(video: Path, split: dict[str, list[str]]) -> bool:
    """Film oznaczony jako bez koguta i NIE testowy."""
    if video.name in split["test"]:
        log.warning("POMIJAM %s – film testowy (labels/split.yaml)", video.name)
        return False
    label = find_labels(video, resolve_path("labels"))
    if label is None or load_labels(label).category not in NEGATIVE_CATEGORIES:
        log.warning("POMIJAM %s – brak oznaczenia negative / hard_negative_dashcam", video.name)
        return False
    return True


def alarm_frames(debug_path: Path, fps: float, min_gap_s: float) -> dict[int, list[Box]]:
    """Klatki z alarmem (ramki plam w pikselach oryginału), co najmniej min_gap_s od poprzedniej."""
    picked: dict[int, list[Box]] = {}
    last = -10**9
    for line in debug_path.open():
        record = json.loads(line)
        boxes = [Box(*c["box"]) for c in record.get("candidates", []) if c.get("alarm")]
        if boxes and record["frame_id"] - last >= min_gap_s * fps:
            picked[record["frame_id"]] = boxes
            last = record["frame_id"]
    return picked


def thin(frames: dict[int, list[Box]], limit: int, rng: random.Random) -> dict[int, list[Box]]:
    """Najwyżej `limit` klatek na film (losowo, żeby objąć cały przebieg)."""
    if len(frames) <= limit:
        return frames
    return {k: frames[k] for k in sorted(rng.sample(sorted(frames), limit))}


def save_film(video: Path, picks: dict[int, list[Box]], out: Path, config: dict) -> int:
    """Jedno przejście po filmie: zapis całych klatek i wycinków ROI wokół alarmujących plam."""
    reader, roi_cfg, saved = VideoReader(video, config["video"]), config["detector"]["models"]["lightbar_model"]["roi"], 0
    sx, sy = reader.info.scale
    last_needed = max(picks)
    for frame_id, _, frame in reader:
        if frame_id > last_needed:
            break
        if frame_id not in picks:
            continue
        h, w = frame.shape[:2]
        stem = f"{video.stem}__f{frame_id:06d}"
        cv2.imwrite(str(out / "frames" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for k, box in enumerate(picks[frame_id]):
            x0, y0, x1, y1 = roi_around(box.scale(1 / sx, 1 / sy), roi_cfg, w, h).to_int()
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                cv2.imwrite(str(out / "review" / f"{stem}__c{k}.jpg"), frame[y0:y1, x0:x1])
                saved += 1
    reader.close()
    return saved


def collect(runs: list[Path], per_film: int, min_gap_s: float) -> None:
    """Krok 1: wycinki i klatki z alarmów do przeglądu."""
    config, split, rng = load_config(), load_split(resolve_path(SPLIT_FILE)), random.Random(0)
    out = resolve_path(WORK_DIR)
    for sub in ("review", "frames"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    done = {f.name.split("__f")[0] for f in (out / "frames").glob("*.jpg")}
    for film_dir in sorted(d for run in runs for d in run.iterdir() if (d / "debug.jsonl").exists()):
        if not (film_dir / "stats.json").exists():
            log.info("POMIJAM %s – przebieg jeszcze trwa (brak stats.json)", film_dir.name)
            continue
        stats = json.loads((film_dir / "stats.json").read_text())
        video = resolve_path(stats["video"])
        if video.stem in done:
            log.info("POMIJAM %s – już zebrany (przegląd zostaje; od nowa: usuń %s)", video.name, out)
            continue
        if not video.exists() or not is_negative_film(video, split):
            continue
        picks = thin(alarm_frames(film_dir / "debug.jsonl", stats["video_fps"], min_gap_s), per_film, rng)
        if picks:
            log.info("%s: %d klatek z alarmem -> %d wycinków", video.name, len(picks),
                     save_film(video, picks, out, config))
    log.info("Przejrzyj %s – usuń wycinki z PRAWDZIWYM kogutem, potem: python scripts/mine_negatives.py apply",
             out / "review")
    if sys.platform == "darwin":
        subprocess.run(["open", str(out / "review")], check=False)


def reviewed() -> tuple[dict[str, list[Path]], set[str]]:
    """Wycinki, które zostały po przeglądzie (per klatka), i klatki z usuniętym wycinkiem."""
    out = resolve_path(WORK_DIR)
    kept: dict[str, list[Path]] = defaultdict(list)
    for crop in sorted((out / "review").glob("*.jpg")):
        kept[crop.stem.rsplit("__c", 1)[0]].append(crop)
    rejected = {f.stem for f in (out / "frames").glob("*.jpg")} - set(kept)
    return kept, rejected


def write_negative(image: Path, dst: Path) -> None:
    """Kopia zdjęcia + pusta etykieta YOLO (= brak obiektów)."""
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, dst / "images" / image.name)
    (dst / "labels" / f"{image.stem}.txt").write_text("")


def clean_previous() -> None:
    """Usuwa wynik poprzedniego `apply` (żeby wycinki skasowane w przeglądzie nie zostały w zbiorze)."""
    shutil.rmtree(resolve_path(LIGHTBAR_OUT), ignore_errors=True)
    for sub, suffix in (("images", ".jpg"), ("labels", ".txt")):
        for f in (resolve_path(VEHICLE_OUT) / sub).glob(f"*__f[0-9]*{suffix}"):
            f.unlink()


def apply(max_vehicle: int) -> None:
    """Krok 3: przejrzane negatywy -> surowe zbiory + split.yaml."""
    kept, rejected = reviewed()
    if len(rejected) > len(kept):
        raise SystemExit(f"W przeglądzie usunięto {len(rejected)} klatek, zostało {len(kept)}. Usuwa się TYLKO "
                         "wycinki z prawdziwym kogutem (reszta to negatywy do treningu). Od nowa: "
                         "rm -rf datasets/raw/hard_negatives/{review,frames} i krok collect.")
    frames_dir, rng = resolve_path(WORK_DIR) / "frames", random.Random(0)
    clean_previous()
    frame_stems = sorted(kept)
    for stem in sorted(rng.sample(frame_stems, min(max_vehicle, len(frame_stems)))):
        write_negative(frames_dir / f"{stem}.jpg", resolve_path(VEHICLE_OUT))
    crops = [c for stem in frame_stems for c in kept[stem]]
    for crop in crops:
        write_negative(crop, resolve_path(LIGHTBAR_OUT))
    (resolve_path(VEHICLE_OUT).parent / "data.yaml").write_text("names: []\n")
    films = sorted({f"{s.split('__f')[0]}.mp4" for s in frame_stems})
    split_path = resolve_path(SPLIT_FILE)
    split = load_split(split_path)
    split["train"] = sorted(set(split["train"]) | set(films))
    split_path.write_text(yaml.safe_dump(split, allow_unicode=True), encoding="utf-8")
    log.info("Klatki (vehicle): %d z %d (odrzucone w przeglądzie: %d), wycinki (lightbar): %d, filmy: %d",
             min(max_vehicle, len(frame_stems)), len(frame_stems), len(rejected), len(crops), len(films))
    log.info("Dalej: bash scripts/retrain.sh all --finetune")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="wycinki z alarmów do przeglądu")
    c.add_argument("runs", nargs="+", type=Path, help="katalogi outputs/all_<czas>")
    c.add_argument("--per-film", type=int, default=60, help="najwyżej tyle klatek z jednego filmu")
    c.add_argument("--min-gap-s", type=float, default=2.0, help="odstęp między wybranymi klatkami")
    a = sub.add_parser("apply", help="przejrzane negatywy -> zbiory treningowe")
    a.add_argument("--max-vehicle", type=int, default=150,
                   help="najwyżej tyle całych klatek do vehicle (zbiór ma ~410 zdjęć – negatywy ok. 25%%)")
    args = parser.parse_args()
    if args.cmd == "collect":
        collect([resolve_path(r) for r in args.runs], args.per_film, args.min_gap_s)
    else:
        apply(args.max_vehicle)


if __name__ == "__main__":
    main()
