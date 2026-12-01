"""Ścieżka „pojazd najpierw”: co `full_frame.interval_s` YOLO na PEŁNEJ klatce.

Po co (pkt 6 specyfikacji): w dzień i przy dalekich pojazdach kogut ma niski kontrast, więc
ścieżka „kogut najpierw” (część A na całej klatce) potrafi go zgubić. Rzadka detekcja
pełnoklatkowa znajduje pojazdy i:
1. przekazuje GÓRNE części ich ramek do BeaconSource jako `focus_rois` – tam część A może
   użyć czulszych progów (atrapa to robi; implementacja może to zignorować),
2. pozwala pominąć YOLO POJAZDÓW na wycinku, gdy kandydat leży na dachu pojazdu już znanego
   z pełnej klatki – mniej wywołań sieci, wyższy FPS. Modele działające TYLKO na wycinkach
   (np. lightbar_model) liczą dalej – weryfikacja koguta zostaje.

Koszt: jedna inferencja co interval_s (np. 0.25 s), niezależnie od liczby kandydatów.
Z `async_inference: true` żądanie wysłane w klatce N odbieramy w pierwszej klatce, w której wynik
jest GOTOWY (sprawdzenie bez czekania) – sieć liczy w tle, gdy pipeline dekoduje i szuka migających
świateł. Czekamy tylko wtedy, gdy wypada następne żądanie, a poprzednie wciąż się liczy.
Największy zysk, gdy model pełnoklatkowy działa na GPU/NPU (`device_full`), a reszta na CPU.
interval_s = 0 -> ścieżka wyłączona, pipeline działa jak wcześniej.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.config import enabled_models, seconds_to_frames
from src.fusion.match import ClassRoles, confirmed_vehicles, in_vehicle_top
from src.types import Box, VehicleDetection


class FullFrameScout:
    """Okresowa detekcja na pełnej klatce i odpowiedzi „czy tu jest znany pojazd?”."""

    def __init__(self, detector: Any, config: dict[str, Any], roles: ClassRoles, fps: float) -> None:
        self.params, self.match_params = config["full_frame"], config["match"]
        self.detector, self.roles = detector, roles
        models = enabled_models(config).values()
        self.enabled = self.params["interval_s"] > 0 and any(m.get("imgsz_full") for m in models)
        # Modele działające TYLKO na wycinkach (np. lightbar_model) liczą wycinek zawsze.
        self.roi_only_models = {name for name, m in enabled_models(config).items()
                                if m.get("imgsz_roi") and not m.get("imgsz_full")}
        self.interval = seconds_to_frames(self.params["interval_s"], fps) if self.enabled else 0
        self.max_age = seconds_to_frames(self.params["max_age_s"], fps)
        self.async_inference = self.params["async_inference"]
        self.detections: list[VehicleDetection] = []
        self.detected_at: int | None = None      # klatka, Z KTÓREJ pochodzą detekcje
        self.requested_at: int | None = None     # klatka ostatniego wysłanego żądania
        self.pending: Any = None                 # żądanie w locie (tryb asynchroniczny)
        self.runs, self.inference_s, self.roi_skipped = 0, 0.0, 0

    def is_due(self, frame_id: int) -> bool:
        """Czy w tej klatce wypada detekcja pełnoklatkowa?"""
        return self.enabled and (self.requested_at is None or frame_id - self.requested_at >= self.interval)

    def update(self, frame: np.ndarray, frame_id: int) -> bool:
        """Odbiera wynik z poprzedniej klatki (async) i wysyła nowe żądanie, jeśli wypada.

        Zwraca True, gdy w tej klatce pojawił się NOWY wynik. `inference_s` = czas czekania
        pipeline'u na sieć (w trybie async zwykle bliski zera).
        """
        start = time.perf_counter()
        due = self.is_due(frame_id)
        fresh = self._collect(wait=due)                 # czekamy tylko, gdy trzeba wysłać nowe
        if due:
            self.requested_at, self.runs = frame_id, self.runs + 1
            self.pending = (frame_id, self.detector.submit_full(frame))
            if not self.async_inference:
                fresh = self._collect(wait=True)
        self.inference_s += time.perf_counter() - start
        return fresh

    def _collect(self, wait: bool) -> bool:
        """Odbiera wynik żądania w locie; bez `wait` tylko wtedy, gdy już jest gotowy."""
        if self.pending is None or not (wait or self.detector.full_ready(self.pending[1])):
            return False
        frame_id, job = self.pending
        self.detections, self.detected_at, self.pending = self.detector.collect_full(job), frame_id, None
        return True

    def fresh(self, frame_id: int) -> list[VehicleDetection]:
        """Wynik ostatniej detekcji, jeśli nie jest starszy niż max_age_s."""
        if self.detected_at is None or frame_id - self.detected_at > self.max_age:
            return []
        return self.detections

    def vehicles(self, frame_id: int) -> list[VehicleDetection]:
        return confirmed_vehicles(self.fresh(frame_id), self.roles, self.match_params)

    def focus_rois(self, frame_id: int, frame_w: int, frame_h: int) -> list[Box]:
        """Górne części znanych pojazdów (tam szukamy koguta czulej)."""
        if not self.params["focus_rois"]:
            return []
        top, above = self.params["focus_top_fraction"], self.match_params["margin_above_frac"]
        return [Box(v.box.x_min, v.box.y_min - above * v.box.height,
                    v.box.x_max, v.box.y_min + top * v.box.height).clip(frame_w, frame_h)
                for v in self.vehicles(frame_id)]

    def known_detections(self, beacon: Box, frame_id: int) -> list[VehicleDetection] | None:
        """Detekcje z pełnej klatki, jeśli kogut leży na dachu znanego pojazdu; None = pełne detect_roi."""
        if not self.params["skip_roi_for_known"]:
            return None
        if any(in_vehicle_top(beacon, v.box, self.match_params) for v in self.vehicles(frame_id)):
            self.roi_skipped += 1
            return self.fresh(frame_id)
        return None
