"""Detektor YOLO uruchamiany przez OpenVINO Runtime (CPU / GPU / NPU).

- detect(frame)               – pełna klatka (imgsz_full),
- detect_roi(frame, beacon)   – wycinek wokół koguta, rozszerzony głównie w dół (imgsz_roi);
                                mały wycinek jest POWIĘKSZANY do imgsz_roi (tylko wycinek, nie klatka),
- detect_rois(frame, beacons) – wiele wycinków naraz, asynchronicznie (AsyncInferQueue).

Może działać na JEDNYM albo KILKU modelach naraz (wariant zapasowy: pojazdy z COCO
+ nasz model koguta) – wyniki są łączone, a role klas decydują o reszcie.
Kod nie zna numerów klas: nazwy z config.yaml (classes.names / detector.extra_models[].names).

Normalizacja (BGR->RGB, /255) jest wbudowana w model (PrePostProcessor); kształty wejść stałe (NPU).

Uruchom: python -m src.inference.vehicle_detector obraz.jpg
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import openvino as ov
from openvino.preprocess import ColorFormat, PrePostProcessor

from src.config import resolve_path
from src.inference.yolo_postprocess import Letterbox, decode_yolo, letterbox
from src.types import Box, VehicleDetection

log = logging.getLogger(__name__)


@dataclass
class ModelSpec:
    """Jeden model: plik, liczba klas i nazwy UŻYWANYCH klas (id spoza `names` są ignorowane)."""

    model_xml: str
    num_model_classes: int
    names: dict[int, str]


def model_specs(detector_cfg: dict[str, Any], classes_cfg: dict[str, Any]) -> list[ModelSpec]:
    """Model główny (classes.names) + opcjonalne detector.extra_models."""
    main = ModelSpec(detector_cfg["model_xml"], classes_cfg["num_model_classes"],
                     {int(k): v for k, v in classes_cfg["names"].items()})
    extra = [ModelSpec(m["model_xml"], m["num_model_classes"], {int(k): v for k, v in m["names"].items()})
             for m in detector_cfg.get("extra_models") or []]
    return [main, *extra]


def build_model(core: ov.Core, xml_path: str, imgsz: int) -> ov.Model:
    """Wczytuje IR, ustala stały rozmiar wejścia i dokleja preprocessing uint8 BGR -> float RGB."""
    model = core.read_model(existing_model_path(xml_path))
    model.reshape({model.inputs[0].get_any_name(): [1, 3, imgsz, imgsz]})
    ppp = PrePostProcessor(model)
    ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")) \
        .set_color_format(ColorFormat.BGR)
    ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
    ppp.input().model().set_layout(ov.Layout("NCHW"))
    return ppp.build()


def existing_model_path(xml_path: str):
    """Ścieżka do modelu albo czytelny błąd z instrukcją (żadnych pobrań w runtime)."""
    path = resolve_path(xml_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Brak modelu {path}. Na Macu uruchom: python -m src.train.export "
            f"(albo skopiuj katalog models/ na laptop). Ścieżka ustawiana w config.yaml (sekcja detector)")
    return path


class YoloModel:
    """Jeden skompilowany model YOLO z kolejką żądań asynchronicznych."""

    def __init__(self, spec: ModelSpec, detector_cfg: dict[str, Any], core: ov.Core) -> None:
        self.spec, self.cfg, self.core = spec, detector_cfg, core
        self._queues: dict[int, ov.AsyncInferQueue] = {}
        self._results: dict[int, np.ndarray] = {}
        self._check_num_classes()

    def _check_num_classes(self) -> None:
        """Liczba klas w modelu musi zgadzać się z configiem – inaczej nazwy klas byłyby błędne."""
        channels = self.core.read_model(existing_model_path(self.spec.model_xml)).outputs[0].partial_shape[1]
        if channels.is_static and channels.get_length() - 4 != self.spec.num_model_classes:
            raise ValueError(f"Model {self.spec.model_xml} ma {channels.get_length() - 4} klas, a config.yaml "
                             f"mówi {self.spec.num_model_classes} (num_model_classes)")

    def _queue(self, imgsz: int) -> ov.AsyncInferQueue:
        """Skompilowany model dla danego rozmiaru wejścia (leniwie, raz na rozmiar)."""
        if imgsz not in self._queues:
            compiled = self.core.compile_model(build_model(self.core, self.spec.model_xml, imgsz),
                                               self.cfg["device"],
                                               {"PERFORMANCE_HINT": self.cfg["performance_hint"]})
            queue = ov.AsyncInferQueue(compiled, self.cfg["num_requests"])
            queue.set_callback(self._on_done)
            self._queues[imgsz] = queue
            log.info("Skompilowano %s na %s (wejście %dx%d)", self.spec.model_xml, self.cfg["device"], imgsz, imgsz)
        return self._queues[imgsz]

    def _on_done(self, request: ov.InferRequest, job_id: int) -> None:
        self._results[job_id] = request.get_output_tensor(0).data.copy()

    def submit(self, images: list[np.ndarray], imgsz: int) -> None:
        """Startuje inferencję wszystkich obrazów (nie czeka)."""
        queue = self._queue(imgsz)
        self._results.clear()
        for job_id, image in enumerate(images):
            queue.start_async({0: image[None]}, userdata=job_id)

    def collect(self, count: int, imgsz: int) -> list[np.ndarray]:
        """Czeka na wyniki z submit()."""
        self._queue(imgsz).wait_all()
        return [self._results[i] for i in range(count)]

    def to_detections(self, output: np.ndarray, lb: Letterbox, region: Box) -> list[VehicleDetection]:
        """Wyjście sieci -> ramki w pikselach pełnej klatki, z nazwami klas z configu."""
        raw = decode_yolo(output, self.cfg["conf_threshold"], self.cfg["nms_iou_threshold"], set(self.spec.names))
        return [VehicleDetection(lb.to_original(box).shift(region.x_min, region.y_min).clip(
                    int(region.x_max), int(region.y_max)), self.spec.names[cls], conf)
                for box, cls, conf in raw]


class VehicleDetector:
    """Jeden lub kilka modeli YOLO; wyniki wszystkich modeli są łączone."""

    def __init__(self, detector_cfg: dict[str, Any], classes_cfg: dict[str, Any],
                 core: ov.Core | None = None) -> None:
        self.cfg = detector_cfg
        core = core or ov.Core()
        self.models = [YoloModel(spec, detector_cfg, core) for spec in model_specs(detector_cfg, classes_cfg)]

    def warmup(self) -> None:
        """Kompiluje wszystkie modele i rozmiary przed startem filmu (żeby nie psuć pomiaru FPS)."""
        for size in (self.cfg["imgsz_full"], self.cfg["imgsz_roi"]):
            dummy = np.zeros((size, size, 3), np.uint8)
            self.detect_regions(dummy, [Box(0, 0, size, size)], size)

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Detekcja na pełnej klatce."""
        return self.detect_regions(frame, [Box(0, 0, frame.shape[1], frame.shape[0])], self.cfg["imgsz_full"])[0]

    def detect_roi(self, frame: np.ndarray, beacon: Box) -> list[VehicleDetection]:
        """Detekcja na wycinku wokół jednego koguta."""
        return self.detect_rois(frame, [beacon])[0]

    def detect_rois(self, frame: np.ndarray, beacons: list[Box]) -> list[list[VehicleDetection]]:
        """Detekcja na wycinkach wokół wielu kogutów naraz (wszystkie żądania równolegle)."""
        h, w = frame.shape[:2]
        return self.detect_regions(frame, [self.roi_for(b, w, h) for b in beacons], self.cfg["imgsz_roi"])

    def roi_for(self, beacon: Box, frame_w: int, frame_h: int) -> Box:
        """Wycinek: kogut rozszerzony wg configu (głównie w dół), nie mniejszy niż min_roi_fraction."""
        r = self.cfg["roi"]
        roi = beacon.expand(r["expand_left"], r["expand_right"], r["expand_up"], r["expand_down"])
        cx, cy = roi.center
        min_side = r["min_roi_fraction"] * frame_h
        half_w, half_h = max(roi.width, min_side) / 2, max(roi.height, min_side) / 2
        return Box(cx - half_w, cy - half_h, cx + half_w, cy + half_h).clip(frame_w, frame_h)

    def detect_regions(self, frame: np.ndarray, regions: list[Box], imgsz: int) -> list[list[VehicleDetection]]:
        """Wycięcie (widok, bez kopii) -> letterbox -> wszystkie modele równolegle -> ramki w pełnej klatce."""
        boxes = [Box(*r.to_int()) for r in regions]
        letterboxed = [letterbox(frame[int(b.y_min):int(b.y_max), int(b.x_min):int(b.x_max)], imgsz)
                       for b in boxes]
        images = [img for img, _ in letterboxed]
        for model in self.models:                 # start wszystkich modeli, potem czekanie
            model.submit(images, imgsz)
        results: list[list[VehicleDetection]] = [[] for _ in boxes]
        for model in self.models:
            for i, out in enumerate(model.collect(len(images), imgsz)):
                results[i].extend(model.to_detections(out, letterboxed[i][1], boxes[i]))
        return results


if __name__ == "__main__":
    import cv2

    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.inference.vehicle_detector <obraz.jpg>")
    cfg = load_config()
    detector = VehicleDetector(cfg["detector"], cfg["classes"])
    for d in detector.detect(cv2.imread(sys.argv[1])):
        log.info("%-14s %.2f %s", d.class_name, d.confidence, d.box.to_list())
