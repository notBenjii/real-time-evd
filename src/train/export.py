"""Eksport modelu YOLO (.pt) do OpenVINO IR (FP16 i/lub INT8 przez NNCF) – uruchamiać na Macu.

Wejście modelu jest dynamiczne; runtime ustala stały rozmiar (imgsz_full / imgsz_roi z configu).

  python -m src.train.export --model vehicle --weights runs/vehicle/<przebieg>/weights/best.pt
      -> models/vehicle/vehicle_fp16/best.xml i models/vehicle/vehicle_int8/best.xml
  python -m src.train.export --weights models/yolo11n.pt --name yolo11n_coco_openvino   # dowolny model

Kalibracja INT8: zbiór z config.yaml -> train.<model>.data. Potem wpisz ścieżkę w
config.yaml -> detector.models.<model>_model.model_xml i uruchom scripts/benchmark_devices.py.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from src.config import load_config, resolve_path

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
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), target)
    xml = next(target.glob("*.xml"))
    log.info("Zapisano %s (%s, klasy: %d)", xml, "INT8" if int8 else "FP16", len(model.names))
    return xml


def export_model(model: str, weights: str, precisions: list[str]) -> list[Path]:
    """Eksport naszego modelu (vehicle/lightbar) w wybranych precyzjach, parametry z configu."""
    cfg = load_config()["train"][model]
    return [export_openvino(weights, f"{model}/{model}_{p}", cfg["imgsz"], p == "int8",
                            str(resolve_path(cfg["data"])) if p == "int8" else None) for p in precisions]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["vehicle", "lightbar"], help="nasz model (ścieżki i imgsz z configu)")
    parser.add_argument("--weights", default="models/yolo11n.pt", help="plik .pt albo nazwa wag, np. yolo11n.pt")
    parser.add_argument("--precision", nargs="+", default=["fp16", "int8"], choices=["fp16", "int8"])
    parser.add_argument("--name", default="yolo11n_coco_openvino", help="katalog w models/ (bez --model)")
    parser.add_argument("--imgsz", type=int, default=640, help="bez --model")
    parser.add_argument("--data", default=None, help="data.yaml do kalibracji INT8 (bez --model)")
    args = parser.parse_args()
    if args.model:
        export_model(args.model, args.weights, args.precision)
        return
    for precision in args.precision if args.data else ["fp16"]:
        suffix = "" if precision == "fp16" else "_int8"
        export_openvino(args.weights, args.name + suffix, args.imgsz, precision == "int8", args.data)


if __name__ == "__main__":
    main()
