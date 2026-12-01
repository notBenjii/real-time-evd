"""Eksport modelu YOLO (.pt) do OpenVINO IR (FP16 lub INT8) – uruchamiać na Macu.

Wejście modelu jest dynamiczne, więc ten sam plik obsługuje pełną klatkę (640)
i wycinek wokół koguta (320).

Przykłady:
  python -m src.train.export --weights yolo11n.pt --name yolo11n_coco_openvino
  python -m src.train.export --weights runs/detect/siren/weights/best.pt --name siren_int8 \
      --int8 --data datasets/merged/data.yaml
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from src.config import resolve_path

log = logging.getLogger(__name__)


def export_openvino(weights: str, name: str, imgsz: int, int8: bool, data: str | None) -> Path:
    """Eksportuje model i przenosi wynik do models/<name>/. Zwraca ścieżkę do .xml."""
    from ultralytics import YOLO  # tylko tutaj – runtime nie importuje ultralytics

    weights_path = resolve_path(weights)
    model = YOLO(str(weights_path) if weights_path.exists() else weights)  # nazwa = pobranie wag COCO
    kwargs = {"format": "openvino", "imgsz": imgsz, "dynamic": True}
    kwargs.update({"int8": True, "data": data} if int8 else {"half": True})
    exported = Path(model.export(**kwargs))
    target = resolve_path("models") / name
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(exported), target)
    xml = next(target.glob("*.xml"))
    log.info("Zapisano %s (klasy: %d). Wpisz tę ścieżkę w config.yaml -> detector.models.<model>.model_xml",
             xml, len(model.names))
    return xml


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/yolo11n.pt", help="plik .pt albo nazwa wag, np. yolo11n.pt")
    parser.add_argument("--name", default="yolo11n_coco_openvino", help="katalog w models/")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--int8", action="store_true", help="kwantyzacja INT8 przez NNCF (wymaga --data)")
    parser.add_argument("--data", default=None, help="data.yaml do kalibracji INT8")
    args = parser.parse_args()
    if args.int8 and not args.data:
        parser.error("--int8 wymaga --data (zbiór do kalibracji)")
    export_openvino(args.weights, args.name, args.imgsz, args.int8, args.data)


if __name__ == "__main__":
    main()
