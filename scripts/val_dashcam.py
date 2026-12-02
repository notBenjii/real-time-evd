"""Kontrola przeuczenia modelu koguta: wynik na kogutach z filmu, którego model NIE widział.

Wycinki z filmów z mine_positives.py --val-films lądują w datasets/lightbar_roi/val_dashcam
(make_roi_dataset). Porównujemy kilka wag naraz: na walidacji z Roboflow (zdjęcia) i na filmie.
Model, który nauczył się „koguta w ogóle”, poprawia się na obu; model przeuczony – tylko na
treningu (strata treningowa spada, a wynik na niewidzianym filmie stoi albo spada).

  python scripts/val_dashcam.py runs/lightbar/<stary>/weights/best.pt runs/lightbar/<nowy>/weights/best.pt
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402

ROI_DIR = "datasets/lightbar_roi"


def evaluate(weights: Path, val_dir: str, imgsz: int, conf: float) -> dict[str, float]:
    """P, R, mAP50 na jednym podzbiorze (val_dir względem datasets/lightbar_roi)."""
    from ultralytics import YOLO
    root = resolve_path(ROI_DIR)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"path": str(root), "train": "train/images", "val": f"{val_dir}/images",
                        "names": {0: "lightbar"}}, f)
    m = YOLO(str(weights)).val(data=f.name, imgsz=imgsz, conf=conf, batch=16, plots=False, verbose=False,
                               device=load_config()["train"]["device"])
    Path(f.name).unlink()
    return {"P": float(m.box.mp), "R": float(m.box.mr), "mAP50": float(m.box.map50)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="+", type=Path, help="best.pt do porównania (np. stary i nowy)")
    parser.add_argument("--conf", type=float, default=None,
                        help="próg pewności (domyślnie jak w runtime: lightbar_model.conf_threshold)")
    args = parser.parse_args()
    cfg = load_config()
    conf = args.conf if args.conf is not None else cfg["detector"]["models"]["lightbar_model"]["conf_threshold"]
    imgsz = cfg["train"]["lightbar"]["imgsz"]
    sets = [("val", "walidacja (Roboflow + film)"), ("val_dashcam", "TYLKO niewidziany film")]
    sets = [(d, name) for d, name in sets if any((resolve_path(ROI_DIR) / d / "images").glob("*.jpg"))]
    rows = [(w, {d: evaluate(resolve_path(w), d, imgsz, conf) for d, _ in sets}) for w in args.weights]
    print(f"\nPróg pewności {conf} (jak w runtime). R = jaki odsetek kogutów model znajduje.")
    header = "".join(f"{name:>34}" for _, name in sets)
    print(f"{'wagi':58}{header}")
    for w, res in rows:
        cells = "".join(f"{'P %.2f  R %.2f  mAP50 %.2f' % (r['P'], r['R'], r['mAP50']):>34}"
                        for r in (res[d] for d, _ in sets))
        print(f"{str(w)[-58:]:58}{cells}")


if __name__ == "__main__":
    main()
