"""Koguty z NASZYCH filmów (dashcam) do dotrenowania modelu koguta – z przeglądem.

Model koguta uczył się na zdjęciach z Roboflow (koguty z bliska, ostre). Na filmach z kamer
samochodowych koguty są małe, rozmyte, prześwietlone (pojedyncza niebieska kopułka straży, belka
w nocy) i model daje im 0.06–0.12 zamiast > 0.2. Tu bierzemy migające plamy z części A, które
wypadają W ODCINKACH z kogutem oznaczonych przez człowieka (labels/<film>.json).

Krok 1 – zbierz (z przebiegów scripts/run_all.sh z debug.jsonl):
  python scripts/mine_positives.py collect outputs/all_<czas> [outputs/all_<czas2> ...]
  -> datasets/raw/video_positives/review/<film>__f<klatka>__c<k>.jpg  (wycinek + narysowana ramka)
     datasets/raw/video_positives/crops/<to samo>.jpg + .txt         (czysty wycinek + etykieta YOLO)
  Ramka: zielona = podpowiedź starego modelu koguta, pomarańczowa = sama plama z części A.
Krok 2 – przegląd: w Finderze USUŃ z review/ wycinki, na których NIE MA koguta
  albo ramka w ogóle nie trafia w kogut (światła stopu, latarnie, odbicia).
Krok 3 – zastosuj:
  python scripts/mine_positives.py apply
  -> datasets/raw/video_positives/lightbar_crops/{train,val}  (make_roi_dataset dokłada je do zbioru
     lightbar; --val-films: całe filmy tylko do walidacji = kontrola przeuczenia)
Potem: bash scripts/retrain.sh lightbar --finetune
Filmy testowe (labels/split.yaml -> test) są zawsze pomijane.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.extract_frames import SPLIT_FILE, load_split  # noqa: E402
from scripts.mine_negatives import thin  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.eval.labels import VideoLabels, find_labels, load_labels  # noqa: E402
from src.inference.vehicle_detector import roi_around  # noqa: E402
from src.pipeline.video_io import VideoReader  # noqa: E402
from src.types import Box  # noqa: E402

log = logging.getLogger("mine_positives")
WORK_DIR = "datasets/raw/video_positives"
LIGHTBAR_OUT = "datasets/raw/video_positives/lightbar_crops"
# Stary model koguta (przed trudnymi negatywami) – widzi rozmyte koguty z filmów lepiej niż nowy.
HINT_MODEL = "runs/lightbar/20261201-145607/weights/best.pt"
VAL_FILMS = "8Zyuo4PMsFg"   # cały film tylko do walidacji (kontrola przeuczenia)
MODEL_COLOR, BLOB_COLOR = (0, 220, 0), (0, 140, 255)


def positive_labels(video: Path, split: dict[str, list[str]]) -> VideoLabels | None:
    """Oznaczenia filmu z kogutem (z odcinkami), który NIE jest testowy; inaczej None."""
    if video.name in split["test"]:
        log.warning("POMIJAM %s – film testowy (labels/split.yaml)", video.name)
        return None
    path = find_labels(video, resolve_path("labels"))
    labels = load_labels(path) if path else None
    if labels is None or labels.category != "positive" or not labels.intervals:
        log.warning("POMIJAM %s – brak oznaczenia positive z odcinkami", video.name)
        return None
    return labels


def blob_frames(debug_path: Path, labels: VideoLabels, fps: float, min_gap_s: float,
                per_frame: int) -> dict[int, list[Box]]:
    """Klatki W ODCINKACH z kogutem -> plamy z części A (najlepsze wg cech), co min_gap_s."""
    picked: dict[int, list[Box]] = {}
    last = -10**9
    for line in debug_path.open():
        record = json.loads(line)
        if not record.get("candidates") or not labels.is_positive(record["timestamp_s"]):
            continue
        if record["frame_id"] - last < min_gap_s * fps:
            continue
        best = sorted(record["candidates"], key=lambda c: -(c.get("feature_score") or 0.0))[:per_frame]
        picked[record["frame_id"]] = [Box(*c["box"]) for c in best]
        last = record["frame_id"]
    return picked


def crop_for(blob: Box, frame: np.ndarray, roi_cfg: dict) -> tuple[Box, Box] | None:
    """(wycinek jak w runtime, plama względem wycinka) albo None dla zbyt małego."""
    h, w = frame.shape[:2]
    crop = roi_around(blob, roi_cfg, w, h)
    x0, y0, x1, y1 = crop.to_int()
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    local = Box(max(blob.x_min, x0), max(blob.y_min, y0),
                min(blob.x_max, x1), min(blob.y_max, y1)).shift(-x0, -y0)
    return Box(x0, y0, x1, y1), local


def hint_box(model, image: np.ndarray, blob: Box, imgsz: int, conf: float) -> Box | None:
    """Najpewniejsza ramka starego modelu, która zahacza o plamę (współrzędne wycinka)."""
    if model is None:
        return None
    result = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0]
    boxes = [(float(c), Box(*map(float, b))) for b, c in
             zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
    touching = [(c, b) for c, b in boxes if b.intersection(blob.expand(0.5, 0.5, 0.5, 0.5)) > 0]
    return max(touching, key=lambda cb: cb[0])[1] if touching else None


def yolo_line(box: Box, w: int, h: int) -> str:
    b = Box(max(0.0, box.x_min), max(0.0, box.y_min), min(float(w), box.x_max), min(float(h), box.y_max))
    cx, cy = b.center
    return f"0 {cx / w:.6f} {cy / h:.6f} {b.width / w:.6f} {b.height / h:.6f}"


def review_image(image: np.ndarray, box: Box, from_model: bool) -> np.ndarray:
    """Wycinek powiększony do >= 256 px z ramką – żeby w Finderze było widać, co oznaczamy."""
    scale = max(1.0, 256 / min(image.shape[:2]))
    big = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = box.scale(scale, scale).to_int()
    cv2.rectangle(big, (x0, y0), (x1, y1), MODEL_COLOR if from_model else BLOB_COLOR, 2)
    return big


def save_film(video: Path, picks: dict[int, list[Box]], out: Path, config: dict, model,
              conf: float) -> tuple[int, int]:
    """Jedno przejście po filmie: czyste wycinki + etykiety + podgląd do przeglądu."""
    lb = config["detector"]["models"]["lightbar_model"]
    reader, roi_cfg = VideoReader(video, config["video"]), lb["roi"]
    sx, sy = reader.info.scale
    saved = from_model = 0
    last_needed = max(picks)
    for frame_id, _, frame in reader:
        if frame_id > last_needed:
            break
        for k, blob in enumerate(picks.get(frame_id, [])):
            found = crop_for(blob.scale(1 / sx, 1 / sy), frame, roi_cfg)
            if found is None:
                continue
            crop, local = found
            x0, y0, x1, y1 = crop.to_int()
            image = np.ascontiguousarray(frame[y0:y1, x0:x1])
            hint = hint_box(model, image, local, lb["imgsz_roi"], conf)
            box = hint or local
            stem = f"{video.stem}__f{frame_id:06d}__c{k}"
            cv2.imwrite(str(out / "crops" / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "crops" / f"{stem}.txt").write_text(yolo_line(box, x1 - x0, y1 - y0) + "\n")
            cv2.imwrite(str(out / "review" / f"{stem}.jpg"), review_image(image, box, hint is not None))
            saved += 1
            from_model += hint is not None
    reader.close()
    return saved, from_model


def load_hint_model(path: str | None):
    if not path:
        return None
    weights = resolve_path(path)
    if not weights.exists():
        log.warning("Brak %s – ramki tylko z plam części A", weights)
        return None
    from ultralytics import YOLO
    return YOLO(str(weights))


def collect(runs: list[Path], per_film: int, min_gap_s: float, per_frame: int, model_path: str | None,
            conf: float) -> None:
    """Krok 1: wycinki z odcinków z kogutem do przeglądu."""
    config, split, rng = load_config(), load_split(resolve_path(SPLIT_FILE)), random.Random(0)
    out = resolve_path(WORK_DIR)
    for sub in ("review", "crops"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    done = {f.name.split("__f")[0] for f in (out / "crops").glob("*.jpg")}
    model = load_hint_model(model_path)
    for film_dir in sorted(d for run in runs for d in run.iterdir() if (d / "debug.jsonl").exists()):
        if not (film_dir / "stats.json").exists():
            log.info("POMIJAM %s – przebieg jeszcze trwa (brak stats.json)", film_dir.name)
            continue
        stats = json.loads((film_dir / "stats.json").read_text())
        video = resolve_path(stats["video"])
        if video.stem in done:
            log.info("POMIJAM %s – już zebrany (przegląd zostaje; od nowa: usuń %s)", video.name, out)
            continue
        labels = positive_labels(video, split) if video.exists() else None
        if labels is None:
            continue
        picks = blob_frames(film_dir / "debug.jsonl", labels, stats["video_fps"], min_gap_s, per_frame)
        picks = thin(picks, per_film, rng)
        if picks:
            saved, hinted = save_film(video, picks, out, config, model, conf)
            log.info("%s: %d klatek -> %d wycinków (ramka z modelu: %d)", video.name, len(picks), saved, hinted)
        else:
            log.info("%s: brak plam części A w odcinkach z kogutem", video.name)
    log.info("Przejrzyj %s – USUŃ wycinki BEZ koguta (albo z ramką obok koguta), "
             "potem: python scripts/mine_positives.py apply", out / "review")
    if sys.platform == "darwin":
        subprocess.run(["open", str(out / "review")], check=False)


def apply(val_films: list[str]) -> None:
    """Krok 3: wycinki po przeglądzie -> lightbar_crops/train, a filmy z val_films -> lightbar_crops/val.

    Cały film w walidacji (nie losowe wycinki): sąsiednie klatki tego samego wozu są prawie identyczne,
    więc losowy podział zawyżałby wynik. Film, którego model nie widział, mierzy, czy nauczył się
    koguta „w ogóle”, a nie tych konkretnych wozów (przeuczenie)."""
    out = resolve_path(WORK_DIR)
    kept = sorted(f.stem for f in (out / "review").glob("*.jpg"))
    total = len(list((out / "crops").glob("*.jpg")))
    if not kept:
        raise SystemExit(f"Nic nie zostało w {out / 'review'} – najpierw krok collect.")
    dst = resolve_path(LIGHTBAR_OUT)
    shutil.rmtree(dst, ignore_errors=True)
    counts = {"train": 0, "val": 0}
    for stem in kept:
        split = "val" if stem.split("__f")[0] in val_films else "train"
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            (dst / split / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(out / "crops" / f"{stem}{ext}", dst / split / sub / f"{stem}{ext}")
        counts[split] += 1
    films = sorted({s.split("__f")[0] for s in kept})
    log.info("Koguty z filmów: %d z %d (odrzucone w przeglądzie: %d) – trening %d, walidacja %d (%s)",
             len(kept), total, total - len(kept), counts["train"], counts["val"], ", ".join(val_films) or "-")
    log.info("Filmy: %s", ", ".join(films))
    if counts["val"] == 0:
        log.warning("Walidacja bez wycinków z filmów – nie zmierzysz przeuczenia (--val-films)")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="wycinki z odcinków z kogutem do przeglądu")
    c.add_argument("runs", nargs="+", type=Path, help="katalogi outputs/all_<czas>")
    c.add_argument("--per-film", type=int, default=150, help="najwyżej tyle klatek z jednego filmu")
    c.add_argument("--min-gap-s", type=float, default=1.0, help="odstęp między wybranymi klatkami")
    c.add_argument("--per-frame", type=int, default=2, help="najwyżej tyle plam z jednej klatki")
    c.add_argument("--hint-model", default=HINT_MODEL, help="best.pt do podpowiedzi ramek ('' = same plamy)")
    c.add_argument("--hint-conf", type=float, default=0.02, help="próg podpowiedzi (nisko – i tak przeglądasz)")
    a = sub.add_parser("apply", help="przejrzane koguty -> zbiór treningowy (+ walidacja z całego filmu)")
    a.add_argument("--val-films", default=VAL_FILMS,
                   help="filmy (bez .mp4, po przecinku) tylko do walidacji; '' = żaden")
    args = parser.parse_args()
    if args.cmd == "collect":
        collect([resolve_path(r) for r in args.runs], args.per_film, args.min_gap_s, args.per_frame,
                args.hint_model, args.hint_conf)
    else:
        apply([f for f in args.val_films.split(",") if f])


if __name__ == "__main__":
    main()
