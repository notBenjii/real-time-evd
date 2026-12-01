"""Detektory YOLO uruchamiane przez OpenVINO Runtime (CPU / GPU / NPU) – kilka NIEZALEŻNYCH modeli.

Domyślnie dwa modele jednoklasowe (config.yaml -> detector.models):
- vehicle_model  – pojazd z kogutem (pełna klatka i wycinki),
- lightbar_model – sam kogut (TYLKO ciasne wycinki wokół migającej plamy).
Każdy ma własny plik, urządzenie, progi, rozmiar wejścia i parametry wycinka.

- detect(frame)               – modele z imgsz_full na pełnej klatce,
- detect_rois(frame, beacons) – modele z imgsz_roi na wycinkach wokół kogutów; wszystkie
                                żądania wszystkich modeli startują razem (asynchronicznie).
- submit_full(frame) / collect_full(job) – pełna klatka bez czekania: liczy się w tle, podczas
                                gdy pipeline robi inne rzeczy (ścieżka „pojazd najpierw”).
Pełna klatka i wycinki mają OSOBNE kolejki żądań, więc mogą być w locie jednocześnie.
Mały wycinek jest POWIĘKSZANY do imgsz_roi (tylko wycinek, nie klatka).
Kod nie zna numerów klas: nazwy z configu (detector.models.*.names).

Normalizacja (BGR->RGB, /255) jest wbudowana w model (PrePostProcessor); kształty wejść stałe (NPU).

Uruchom: python -m src.inference.vehicle_detector obraz.jpg
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from openvino.preprocess import ColorFormat, PrePostProcessor

from src.config import enabled_models, resolve_path
from src.inference.yolo_postprocess import Letterbox, decode_yolo, letterbox
from src.types import Box, VehicleDetection

log = logging.getLogger(__name__)


def existing_model_path(xml_path: str) -> Path:
    """Ścieżka do modelu albo czytelny błąd z instrukcją (żadnych pobrań w runtime)."""
    path = resolve_path(xml_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Brak modelu {path}. Na Macu: python -m src.train.export (albo skopiuj katalog models/ "
            f"na laptop). Ścieżka i włączenie modelu: config.yaml -> detector.models")
    return path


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


def model_num_classes(core: ov.Core, xml_path: str) -> int | None:
    """Liczba klas z kształtu wyjścia (4 + nc, N); None, gdy wymiar dynamiczny."""
    channels = core.read_model(existing_model_path(xml_path)).outputs[0].partial_shape[1]
    return channels.get_length() - 4 if channels.is_static else None


def roi_around(beacon: Box, roi_cfg: dict[str, Any], frame_w: int, frame_h: int) -> Box:
    """Wycinek wokół koguta: rozszerzenie wg configu, nie mniejszy niż min_roi_fraction wysokości.

    Używane w runtime i przy budowie zbioru treningowego wycinków (ta sama geometria).
    """
    r = roi_cfg
    roi = beacon.expand(r["expand_left"], r["expand_right"], r["expand_up"], r["expand_down"])
    cx, cy = roi.center
    min_side = r["min_roi_fraction"] * frame_h
    half_w, half_h = max(roi.width, min_side) / 2, max(roi.height, min_side) / 2
    return Box(cx - half_w, cy - half_h, cx + half_w, cy + half_h).clip(frame_w, frame_h)


class YoloModel:
    """Jeden model YOLO: skompilowany per rozmiar wejścia, z kolejką żądań asynchronicznych."""

    def __init__(self, name: str, cfg: dict[str, Any], common: dict[str, Any], core: ov.Core) -> None:
        self.name, self.cfg, self.common, self.core = name, cfg, common, core
        self.names = {int(k): v for k, v in cfg["names"].items()}
        # Klucz = (rozmiar wejścia, "full" / "roi"): osobne kolejki i wyniki dla pełnej klatki
        # i wycinków, żeby asynchroniczna pełna klatka nie mieszała się z wycinkami.
        self._queues: dict[tuple[int, str], ov.AsyncInferQueue] = {}
        self._results: dict[tuple[int, str], dict[int, np.ndarray]] = {}
        found = model_num_classes(core, cfg["model_xml"])
        if found is not None and found != cfg["num_model_classes"]:
            raise ValueError(f"{name}: model {cfg['model_xml']} ma {found} klas, a config.yaml "
                             f"(detector.models.{name}.num_model_classes) mówi {cfg['num_model_classes']}")

    def _queue(self, imgsz: int, kind: str = "roi") -> ov.AsyncInferQueue:
        """Skompilowany model dla danego rozmiaru wejścia i rodzaju zadania (leniwie, raz)."""
        key = (imgsz, kind)
        if key not in self._queues:
            compiled = self.core.compile_model(build_model(self.core, self.cfg["model_xml"], imgsz),
                                               self.device(kind),
                                               {"PERFORMANCE_HINT": self.common["performance_hint"]})
            queue = ov.AsyncInferQueue(compiled, self.common["num_requests"])
            results: dict[int, np.ndarray] = {}
            queue.set_callback(lambda request, job_id: results.__setitem__(
                job_id, request.get_output_tensor(0).data.copy()))
            self._queues[key], self._results[key] = queue, results
            log.info("Skompilowano %s (%s) na %s, wejście %dx%d (%s)", self.name, self.cfg["model_xml"],
                     self.device(kind), imgsz, imgsz, kind)
        return self._queues[key]

    def device(self, kind: str) -> str:
        """Urządzenie: pełna klatka może mieć własne (device_full), np. GPU/NPU obok CPU dla wycinków."""
        return (self.cfg.get("device_full") or self.cfg["device"]) if kind == "full" else self.cfg["device"]

    def submit(self, images: list[np.ndarray], imgsz: int, kind: str = "roi") -> None:
        """Startuje inferencję wszystkich obrazów (nie czeka)."""
        queue = self._queue(imgsz, kind)
        self._results[(imgsz, kind)].clear()
        for job_id, image in enumerate(images):
            queue.start_async({0: image[None]}, userdata=job_id)

    def ready(self, count: int, imgsz: int, kind: str) -> bool:
        """Czy wszystkie wyniki z submit() już są (bez czekania)?"""
        return len(self._results[(imgsz, kind)]) >= count

    def collect(self, count: int, imgsz: int, kind: str = "roi") -> list[np.ndarray]:
        """Czeka na wyniki z submit()."""
        self._queue(imgsz, kind).wait_all()
        return [self._results[(imgsz, kind)][i] for i in range(count)]

    def to_detections(self, output: np.ndarray, lb: Letterbox, region: Box) -> list[VehicleDetection]:
        """Wyjście sieci -> ramki w pikselach pełnej klatki, z nazwami klas z configu."""
        raw = decode_yolo(output, self.cfg["conf_threshold"], self.cfg["nms_iou_threshold"], set(self.names))
        return [VehicleDetection(lb.to_original(box).shift(region.x_min, region.y_min).clip(
                    int(region.x_max), int(region.y_max)), self.names[cls], conf)
                for box, cls, conf in raw]

    def roi_for(self, beacon: Box, frame_w: int, frame_h: int) -> Box:
        """Wycinek tego modelu (parametry `roi` z jego configu)."""
        return roi_around(beacon, self.cfg["roi"], frame_w, frame_h)


def plausible(detection: VehicleDetection, frame_w: int, frame_h: int, limits: dict[str, float]) -> bool:
    """Czy ramka może być obiektem w scenie? Ramka na pół kadru to zwykle ściana, droga albo
    maska własnego auta – dopasowanie „plama na dachu” liczy margines proporcjonalnie do wysokości
    ramki, więc taka ramka „łapie” prawie każde światło w górnej części kadru (fałszywy alarm)."""
    area_frac = detection.box.area / max(frame_w * frame_h, 1)
    return area_frac <= limits["max_area_frac"] and detection.box.height / max(frame_h, 1) <= limits["max_height_frac"]


class VehicleDetector:
    """Zestaw niezależnych modeli; wyniki wszystkich są łączone (role klas decydują o reszcie)."""

    def __init__(self, config: dict[str, Any], core: ov.Core | None = None) -> None:
        core = core or ov.Core()
        common = config["detector"]
        if common.get("cache_dir"):              # kompilacja na GPU/NPU tylko za pierwszym razem
            cache = resolve_path(common["cache_dir"])
            cache.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache)})
        self.models = [YoloModel(n, m, common, core) for n, m in enabled_models(config).items()]
        self.box_limits = common["max_box"]
        self.rejected_boxes = 0                  # ramki odrzucone przez plausible() (statystyki)
        if not self.models:
            raise ValueError("Żaden model nie jest włączony (config.yaml -> detector.models.*.enabled)")

    def describe(self) -> dict[str, dict[str, Any]]:
        """Użyte modele i urządzenia (do stats.json)."""
        return {m.name: {"model_xml": m.cfg["model_xml"], "device": m.cfg["device"],
                         "device_full": m.device("full")} for m in self.models}

    def warmup(self) -> None:
        """Kompiluje wszystkie modele i rozmiary przed startem filmu (żeby nie psuć pomiaru FPS)."""
        for model in self.models:
            for kind in ("full", "roi"):
                size = model.cfg.get(f"imgsz_{kind}")
                if size:
                    model.submit([np.zeros((size, size, 3), np.uint8)], size, kind)
                    model.collect(1, size, kind)

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Detekcja na pełnej klatce (modele z imgsz_full) – czeka na wynik."""
        return self.collect_full(self.submit_full(frame))

    def submit_full(self, frame: np.ndarray) -> list:
        """Startuje detekcję na pełnej klatce i NIE czeka. Klatka jest od razu zmniejszana
        (letterbox = nowa tablica), więc oryginał można dalej używać / zwolnić."""
        full = Box(0, 0, frame.shape[1], frame.shape[0])
        jobs = [(m, m.cfg["imgsz_full"], [full]) for m in self.models if m.cfg.get("imgsz_full")]
        return self._submit(frame, jobs, "full")

    def full_ready(self, job: list) -> bool:
        """Czy wynik submit_full() jest gotowy (sprawdzenie bez czekania)?"""
        return all(model.ready(len(boxes), imgsz, "full") for model, imgsz, boxes, *_ in job)

    def collect_full(self, job: list) -> list[VehicleDetection]:
        """Czeka na wynik submit_full()."""
        return self._collect(job, 1, "full")[0]

    def detect_roi(self, frame: np.ndarray, beacon: Box) -> list[VehicleDetection]:
        """Detekcja na wycinkach wokół jednego koguta."""
        return self.detect_rois(frame, [beacon])[0]

    def detect_rois(self, frame: np.ndarray, beacons: list[Box],
                    only: set[str] | None = None) -> list[list[VehicleDetection]]:
        """Dla każdego koguta: detekcje modeli z imgsz_roi (każdy na swoim wycinku).

        `only` = nazwy modeli do uruchomienia (np. tylko lightbar_model, gdy pojazd jest już znany).
        """
        h, w = frame.shape[:2]
        jobs = [(m, m.cfg["imgsz_roi"], [m.roi_for(b, w, h) for b in beacons])
                for m in self.models if m.cfg.get("imgsz_roi") and (only is None or m.name in only)]
        return self._run(frame, jobs, len(beacons))

    def _run(self, frame: np.ndarray, jobs: list, count: int) -> list[list[VehicleDetection]]:
        """Wszystkie modele startują razem, potem zbieramy wyniki."""
        return self._collect(self._submit(frame, jobs, "roi"), count, "roi")

    def _submit(self, frame: np.ndarray, jobs: list, kind: str) -> list:
        """Letterbox (wycinki = widoki, bez kopii klatki) i start żądań wszystkich modeli."""
        prepared = []
        for model, imgsz, regions in jobs:
            boxes = [Box(*r.to_int()) for r in regions]
            letterboxed = [letterbox(frame[int(b.y_min):int(b.y_max), int(b.x_min):int(b.x_max)], imgsz)
                           for b in boxes]
            model.submit([img for img, _ in letterboxed], imgsz, kind)
            prepared.append((model, imgsz, boxes, [lb for _, lb in letterboxed], frame.shape[:2]))
        return prepared

    def _collect(self, prepared: list, count: int, kind: str) -> list[list[VehicleDetection]]:
        """Czeka na żądania z _submit(), przelicza wyniki na piksele pełnej klatki i odrzuca
        nieprawdopodobne ramki (plausible())."""
        results: list[list[VehicleDetection]] = [[] for _ in range(count)]
        for model, imgsz, boxes, letterboxes, (frame_h, frame_w) in prepared:
            for i, out in enumerate(model.collect(len(boxes), imgsz, kind)):
                dets = model.to_detections(out, letterboxes[i], boxes[i])
                kept = [d for d in dets if plausible(d, frame_w, frame_h, self.box_limits)]
                self.rejected_boxes += len(dets) - len(kept)
                results[i].extend(kept)
        return results


if __name__ == "__main__":
    import cv2

    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.inference.vehicle_detector <obraz.jpg>")
    detector = VehicleDetector(load_config())
    for d in detector.detect(cv2.imread(sys.argv[1])):
        log.info("%-14s %.2f %s", d.class_name, d.confidence, d.box.to_list())
