"""Detektor pojazdów YOLO uruchamiany przez OpenVINO Runtime (CPU / GPU / NPU).

- detect(frame)               – pełna klatka (imgsz_full),
- detect_roi(frame, beacon)   – wycinek wokół koguta, rozszerzony głównie w dół (imgsz_roi),
- detect_rois(frame, beacons) – wiele wycinków naraz, asynchronicznie (AsyncInferQueue).

Normalizacja (BGR->RGB, /255) jest wbudowana w model (PrePostProcessor), więc działa na
urządzeniu, a my podajemy surowe uint8. Kształty wejść są stałe (wymóg NPU).

Uruchom: python -m src.inference.vehicle_detector obraz.jpg
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import numpy as np
import openvino as ov
from openvino.preprocess import ColorFormat, PrePostProcessor

from src.config import resolve_path
from src.inference.yolo_postprocess import Letterbox, decode_yolo, letterbox
from src.types import Box, VehicleDetection

log = logging.getLogger(__name__)


def build_model(core: ov.Core, xml_path: str, imgsz: int) -> ov.Model:
    """Wczytuje IR, ustala stały rozmiar wejścia i dokleja preprocessing uint8 BGR -> float RGB."""
    path = resolve_path(xml_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Brak modelu {path}. Na Macu uruchom: python -m src.train.export "
            f"(albo skopiuj katalog models/ na laptop). Ścieżka: config.yaml -> detector.model_xml")
    model = core.read_model(path)
    model.reshape({model.inputs[0].get_any_name(): [1, 3, imgsz, imgsz]})
    ppp = PrePostProcessor(model)
    ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")) \
        .set_color_format(ColorFormat.BGR)
    ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
    ppp.input().model().set_layout(ov.Layout("NCHW"))
    return ppp.build()


class VehicleDetector:
    """YOLO przez OpenVINO. Nazwy klas wyłącznie z config.yaml (classes.names)."""

    def __init__(self, detector_cfg: dict[str, Any], classes_cfg: dict[str, Any],
                 core: ov.Core | None = None) -> None:
        self.cfg = detector_cfg
        self.names = {int(k): v for k, v in classes_cfg["names"].items()}
        self.core = core or ov.Core()
        self.device = detector_cfg["device"]
        self._queues: dict[int, ov.AsyncInferQueue] = {}
        self._results: dict[int, np.ndarray] = {}
        self._check_num_classes(classes_cfg["num_model_classes"])

    def _check_num_classes(self, expected: int) -> None:
        """Liczba klas w modelu musi zgadzać się z configiem – inaczej role byłyby błędne."""
        channels = self.core.read_model(resolve_path(self.cfg["model_xml"])).outputs[0].partial_shape[1]
        if channels.is_static and channels.get_length() - 4 != expected:
            raise ValueError(f"Model ma {channels.get_length() - 4} klas, a config.yaml "
                             f"(classes.num_model_classes) mówi {expected}")

    def _queue(self, imgsz: int) -> ov.AsyncInferQueue:
        """Skompilowany model dla danego rozmiaru wejścia (leniwie, raz na rozmiar)."""
        if imgsz not in self._queues:
            model = build_model(self.core, self.cfg["model_xml"], imgsz)
            compiled = self.core.compile_model(model, self.device,
                                               {"PERFORMANCE_HINT": self.cfg["performance_hint"]})
            queue = ov.AsyncInferQueue(compiled, self.cfg["num_requests"])
            queue.set_callback(self._on_done)
            self._queues[imgsz] = queue
            log.info("Skompilowano detektor %s na %s (wejście %dx%d)",
                     self.cfg["model_xml"], self.device, imgsz, imgsz)
        return self._queues[imgsz]

    def _on_done(self, request: ov.InferRequest, job_id: int) -> None:
        self._results[job_id] = request.get_output_tensor(0).data.copy()

    def warmup(self) -> None:
        """Kompiluje oba rozmiary przed startem filmu (żeby nie psuć pomiaru FPS)."""
        for size in (self.cfg["imgsz_full"], self.cfg["imgsz_roi"]):
            self._infer_many([np.zeros((size, size, 3), np.uint8)], size)

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Detekcja na pełnej klatce."""
        return self.detect_regions(frame, [Box(0, 0, frame.shape[1], frame.shape[0])],
                                   self.cfg["imgsz_full"])[0]

    def detect_roi(self, frame: np.ndarray, beacon: Box) -> list[VehicleDetection]:
        """Detekcja na wycinku wokół jednego koguta."""
        return self.detect_rois(frame, [beacon])[0]

    def detect_rois(self, frame: np.ndarray, beacons: list[Box]) -> list[list[VehicleDetection]]:
        """Detekcja na wycinkach wokół wielu kogutów naraz (wszystkie żądania równolegle)."""
        h, w = frame.shape[:2]
        regions = [self.roi_for(b, w, h) for b in beacons]
        return self.detect_regions(frame, regions, self.cfg["imgsz_roi"])

    def roi_for(self, beacon: Box, frame_w: int, frame_h: int) -> Box:
        """Wycinek: kogut rozszerzony wg configu (głównie w dół), nie mniejszy niż min_size_px."""
        r = self.cfg["roi"]
        roi = beacon.expand(r["expand_left"], r["expand_right"], r["expand_up"], r["expand_down"])
        cx, cy = roi.center
        half_w, half_h = max(roi.width, r["min_size_px"]) / 2, max(roi.height, r["min_size_px"]) / 2
        return Box(cx - half_w, cy - half_h, cx + half_w, cy + half_h).clip(frame_w, frame_h)

    def detect_regions(self, frame: np.ndarray, regions: list[Box], imgsz: int) -> list[list[VehicleDetection]]:
        """Wspólna ścieżka: wycięcie (widok, bez kopii) -> letterbox -> inferencja -> ramki w pełnej klatce."""
        crops, boxes = [], []
        for region in regions:
            x0, y0, x1, y1 = region.to_int()
            crops.append(frame[y0:y1, x0:x1])
            boxes.append(Box(x0, y0, x1, y1))
        letterboxed = [letterbox(c, imgsz) for c in crops]
        outputs = self._infer_many([img for img, _ in letterboxed], imgsz)
        return [self._to_detections(out, lb, region)
                for out, (_, lb), region in zip(outputs, letterboxed, boxes)]

    def _infer_many(self, images: list[np.ndarray], imgsz: int) -> list[np.ndarray]:
        """Uruchamia wszystkie obrazy asynchronicznie i czeka na komplet."""
        queue = self._queue(imgsz)
        self._results.clear()
        for job_id, image in enumerate(images):
            queue.start_async({0: image[None]}, userdata=job_id)
        queue.wait_all()
        return [self._results[i] for i in range(len(images))]

    def _to_detections(self, output: np.ndarray, lb: Letterbox, region: Box) -> list[VehicleDetection]:
        raw = decode_yolo(output, self.cfg["conf_threshold"], self.cfg["nms_iou_threshold"], set(self.names))
        return [VehicleDetection(lb.to_original(box).shift(region.x_min, region.y_min).clip(
                    int(region.x_max), int(region.y_max)), self.names[cls], conf)
                for box, cls, conf in raw]


if __name__ == "__main__":
    import cv2

    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.inference.vehicle_detector <obraz.jpg>")
    cfg = load_config()
    detector = VehicleDetector(cfg["detector"], cfg["classes"])
    image = cv2.imread(sys.argv[1])
    for d in detector.detect(image):
        log.info("%-14s %.2f %s", d.class_name, d.confidence, d.box.to_list())
