"""Stabilne ramki pojazdów w wyniku (bez migotania – jury ocenia wzrokowo).

Skąd migotanie bez wygładzania:
- wynik YOLO jest cachowany per track (verify_interval_s), więc ramka stoi, a potem skacze,
- ramka przeskakuje między wykrytą przez YOLO a szacowaną z koguta (fallback),
- kilka plam jednego koguta na zmianę „prowadzi” pojazd.

Rozwiązanie (per pojazd z alarmem, między klatkami):
1. dopasowanie do pojazdu z poprzedniej klatki (IoU albo kogut w jego ramce),
2. średnia wykładnicza (EMA) ramki i pewności; stała czasowa w SEKUNDACH (niezależna od FPS),
3. gdy pojazd był niedawno WYKRYTY przez YOLO, ramka z fallbacku go nie nadpisuje,
4. świeża detekcja pełnoklatkowa (ścieżka „pojazd najpierw”) poprawia pozycję pojazdu.
Ta sama ramka trafia do JSONL i na wideo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from src.config import seconds_to_frames
from src.types import Box, EmergencyVehicle, VehicleDetection


def lerp_box(old: Box, new: Box, alpha: float) -> Box:
    """old + alpha * (new - old) dla każdej krawędzi."""
    return Box(old.x_min + alpha * (new.x_min - old.x_min), old.y_min + alpha * (new.y_min - old.y_min),
               old.x_max + alpha * (new.x_max - old.x_max), old.y_max + alpha * (new.y_max - old.y_max))


@dataclass
class SmoothedVehicle:
    vehicle_id: int
    box: Box
    confidence: float
    detected_at: int | None      # ostatnia klatka, w której ramka pochodziła z YOLO


class VehicleSmoother:
    """Wygładza ramki pojazdów z alarmem; pojazd bez alarmu w klatce znika od razu."""

    def __init__(self, params: dict[str, Any], fps: float) -> None:
        self.enabled = params["enabled"]
        tau = params["time_constant_s"]
        self.alpha = 1.0 if tau <= 0 else 1.0 - math.exp(-1.0 / (fps * tau))
        self.match_iou = params["match_iou"]
        self.full_frame_iou = params["full_frame_iou"]
        self.prefer_detected = seconds_to_frames(params["prefer_detected_s"], fps)
        self.states: list[SmoothedVehicle] = []
        self._next_id = 1

    def update(self, vehicles: list[EmergencyVehicle], frame_id: int,
               full_frame: list[VehicleDetection] | None = None) -> list[EmergencyVehicle]:
        """Pojazdy z bieżącej klatki -> te same pojazdy ze stabilnymi ramkami."""
        if not self.enabled:
            return vehicles
        vehicles = [self._refresh(v, full_frame) for v in vehicles] if full_frame else vehicles
        kept, result = [], []
        for v in sorted(vehicles, key=lambda x: x.confidence, reverse=True):
            state = self._match(v, [s for s in self.states if s not in kept])
            state = self._smooth(state, v, frame_id) if state else self._new(v, frame_id)
            kept.append(state)
            result.append(replace(v, box=state.box, confidence=state.confidence, track_id=state.vehicle_id))
        self.states = kept
        return result

    def _refresh(self, v: EmergencyVehicle, full_frame: list[VehicleDetection]) -> EmergencyVehicle:
        """Świeża detekcja pełnoklatkowa tego samego pojazdu -> aktualniejsza ramka."""
        best = max(full_frame, key=lambda d: d.box.iou(v.box), default=None)
        if best is None or best.box.iou(v.box) < self.full_frame_iou:
            return v
        return replace(v, box=best.box, detected=True)

    def _match(self, v: EmergencyVehicle, free: list[SmoothedVehicle]) -> SmoothedVehicle | None:
        """Ten sam pojazd co w poprzedniej klatce: IoU albo jego kogut w poprzedniej ramce."""
        anchor = (v.lightbar_box or v.box).center
        candidates = [s for s in free if s.box.iou(v.box) >= self.match_iou or s.box.contains_point(*anchor)]
        return max(candidates, key=lambda s: s.box.iou(v.box), default=None)

    def _smooth(self, state: SmoothedVehicle, v: EmergencyVehicle, frame_id: int) -> SmoothedVehicle:
        recently_detected = state.detected_at is not None and frame_id - state.detected_at <= self.prefer_detected
        if v.detected or not recently_detected:      # fallback nie nadpisuje niedawnej ramki z YOLO
            state.box = lerp_box(state.box, v.box, self.alpha)
        state.confidence += self.alpha * (v.confidence - state.confidence)
        if v.detected:
            state.detected_at = frame_id
        return state

    def _new(self, v: EmergencyVehicle, frame_id: int) -> SmoothedVehicle:
        state = SmoothedVehicle(self._next_id, v.box, v.confidence, frame_id if v.detected else None)
        self._next_id += 1
        return state
