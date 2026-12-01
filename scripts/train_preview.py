"""Podgląd na żywo, co model koguta widzi W TRAKCIE treningu – siatka wycinków z ramkami.

Po każdej epoce Ultralytics zapisuje weights/last.pt. Ten skrypt (osobny proces, CPU, ~1 s na
epokę – trening na MPS nie zwalnia) bierze świeże wagi i przepuszcza przez nie stałe wycinki:
  - koguty z filmu, którego model NIE widzi w treningu (datasets/lightbar_roi/val_dashcam),
  - kilka wycinków bez koguta z walidacji (czy nie zgłasza fałszywych).
Kolory: niebieski = prawdziwy kogut (etykieta), zielony = model (z pewnością), czerwony = model
zgłosił coś na wycinku bez koguta. Próg = lightbar_model.conf_threshold (jak w runtime).
Na górze: epoka, ile kogutów znalazł, ile fałszywych. q = zamknij (trening działa dalej).

  python scripts/train_preview.py --wait-new        # czeka na nowy przebieg (scripts/train_ai.sh)
  python scripts/train_preview.py --run runs/lightbar/<czas>
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402

ROI_DIR = "datasets/lightbar_roi"
TILE = 200
GT, PRED, FALSE = (255, 120, 0), (0, 220, 0), (0, 0, 255)


def pick_images(n_pos: int, n_neg: int) -> list[tuple[Path, list[list[float]]]]:
    """Stałe wycinki: koguty z niewidzianego filmu + wycinki bez koguta z walidacji."""
    root, rng = resolve_path(ROI_DIR), random.Random(0)

    def with_labels(split: str, positive: bool) -> list[tuple[Path, list[list[float]]]]:
        out = []
        for img in sorted((root / split / "images").glob("*.jpg")):
            lab = root / split / "labels" / f"{img.stem}.txt"
            rows = [list(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if l.strip()] \
                if lab.exists() else []
            if bool(rows) == positive:
                out.append((img, rows))
        return out

    pos = with_labels("val_dashcam", True) or with_labels("val", True)
    neg = [x for x in with_labels("val", False) if not x[0].name.startswith("vidpos")]
    return rng.sample(pos, min(n_pos, len(pos))) + rng.sample(neg, min(n_neg, len(neg)))


def find_run(wait_new: bool, since: float) -> Path:
    while True:
        runs = sorted((r for r in resolve_path("runs/lightbar").glob("2*") if r.is_dir()),
                      key=lambda r: r.stat().st_mtime)
        runs = [r for r in runs if not wait_new or r.stat().st_ctime >= since]
        if runs:
            return runs[-1]
        time.sleep(3)


def draw(img: np.ndarray, gt: list[list[float]], preds: list[tuple[list[float], float]]) -> tuple[np.ndarray, int, int]:
    """Kafel z ramkami; zwraca (kafel, znalezione koguty, fałszywe ramki)."""
    h, w = img.shape[:2]
    s = TILE / max(h, w)
    tile = np.zeros((TILE, TILE, 3), np.uint8)
    small = cv2.resize(img, (int(w * s), int(h * s)))
    tile[:small.shape[0], :small.shape[1]] = small
    for cx, cy, bw, bh in gt:
        x0, y0 = int((cx - bw / 2) * w * s), int((cy - bh / 2) * h * s)
        cv2.rectangle(tile, (x0, y0), (int(x0 + bw * w * s), int(y0 + bh * h * s)), GT, 1)
    for (x0, y0, x1, y1), conf in preds:
        color = PRED if gt else FALSE
        cv2.rectangle(tile, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), color, 2)
        cv2.putText(tile, f"{conf:.2f}", (int(x0 * s), max(10, int(y0 * s) - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1)
    return tile, int(bool(gt) and bool(preds)), 0 if gt else len(preds)


def render(weights: Path, items: list, conf: float, imgsz: int, epoch: int, total: int) -> np.ndarray:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    images = [cv2.imread(str(p)) for p, _ in items]
    results = model.predict(images, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
    tiles, found, false = [], 0, 0
    for img, (_, gt), r in zip(images, items, results):
        preds = list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))
        tile, f, fa = draw(img, gt, preds)
        tiles.append(tile); found += f; false += fa
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    n_pos = sum(1 for _, gt in items if gt)
    head = np.zeros((40, grid.shape[1], 3), np.uint8)
    text = (f"epoka {epoch}/{total}   koguty z NIEWIDZIANEGO filmu: {found}/{n_pos}   "
            f"falszywe na wycinkach bez koguta: {false}   (prog {conf})")
    cv2.putText(head, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([head, grid])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--wait-new", action="store_true")
    parser.add_argument("--pos", type=int, default=18, help="ile kogutów z niewidzianego filmu")
    parser.add_argument("--neg", type=int, default=6, help="ile wycinków bez koguta")
    args = parser.parse_args()
    cfg = load_config()
    conf = cfg["detector"]["models"]["lightbar_model"]["conf_threshold"]
    imgsz, total = cfg["train"]["lightbar"]["imgsz"], cfg["train"]["common"]["epochs"]
    run = resolve_path(args.run) if args.run else find_run(args.wait_new, time.time() - 5)
    print(f"Podgląd: {run}  (q = zamknij)")
    items = pick_images(args.pos, args.neg)
    last_mtime, window = 0.0, f"Trening koguta na zywo - {run.name}"
    canvas = np.zeros((300, 900, 3), np.uint8)
    cv2.putText(canvas, "Czekam na 1. epoke...", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    tmp = Path(tempfile.mkdtemp()) / "last.pt"
    while True:
        weights = run / "weights" / "last.pt"
        if weights.exists() and weights.stat().st_mtime != last_mtime:
            time.sleep(1.0)                              # dokończenie zapisu pliku
            last_mtime = weights.stat().st_mtime
            shutil.copy2(weights, tmp)                   # kopia – trening może nadpisać w trakcie
            csv = run / "results.csv"
            epoch = max(0, len(csv.read_text().splitlines()) - 1) if csv.exists() else 0
            try:
                canvas = render(tmp, items, conf, imgsz, epoch, total)
            except Exception as e:                       # noqa: BLE001 – podgląd nie może przerwać treningu
                print("Pomijam epokę:", e)
        cv2.imshow(window, canvas)
        if cv2.waitKey(1000) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
