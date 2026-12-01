# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Jednorazowe przygotowanie modelu YOLO. Model „surowy” (plik .pt, format
# biblioteki Ultralytics) zamieniamy na format OpenVINO (.xml + .bin), który
# czyta src/vehicles.py. Wynik ląduje w models/yolo11n_coco_openvino/.
#
# Wymaga dodatkowej biblioteki ultralytics (duża – NIE jest potrzebna do
# samego działania aplikacji, tylko do tego jednego kroku):
#     pip install ultralytics
#     python scripts/export_model.py yolo11n.pt
# Jeśli pliku yolo11n.pt nie ma, Ultralytics sam go pobierze (ok. 5 MB).
# =============================================================================

import shutil                            # przenoszenie i usuwanie folderów
import sys
from pathlib import Path

from ultralytics import YOLO             # biblioteka twórców modelu YOLO

ROOT = Path(__file__).resolve().parent.parent           # główny folder projektu


# Eksportuje model i przenosi wynik do models/<name>/. Wyjście: ścieżka do pliku .xml.
def export(weights, name="yolo11n_coco_openvino"):
    # half=True = mniejsza precyzja liczb (szybciej, prawie bez straty jakości);
    # dynamic=True = model przyjmie różne rozmiary obrazu (rozmiar ustala src/vehicles.py).
    exported = Path(YOLO(weights).export(format="openvino", half=True, dynamic=True))
    target = ROOT / "models" / name
    if target.exists():
        shutil.rmtree(target)                            # usuń starą wersję
    shutil.move(str(exported), target)
    return next(target.glob("*.xml"))                    # pierwszy (jedyny) plik .xml w folderze


if __name__ == "__main__":
    print(export(sys.argv[1] if len(sys.argv) > 1 else "yolo11n.pt"))
