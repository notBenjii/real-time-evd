"""Wygładzanie w czasie (histereza) per track + łączenie alarmów w pojazdy.

Kogut miga, więc plama znika co chwilę. Dlatego:
- alarm WŁĄCZA się, gdy track jest potwierdzany od co najmniej `on_delay_s`,
- alarm WYŁĄCZA się dopiero po `off_delay_s` bez żadnego potwierdzenia.
Sekundy przeliczamy na klatki wg FPS filmu.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from src.config import seconds_to_frames
from src.fusion.cascade import Decision
from src.types import Box, EmergencyVehicle


@dataclass
class TrackState:
    streak_start: int          # pierwsza klatka obecnej serii potwierdzeń
    last_confirm: int          # ostatnia klatka z potwierdzeniem
    last_decision: Decision    # trzymamy, żeby rysować alarm także w fazie „zgaszony”
    active: bool = False
    lightbars: deque[tuple[int, Box]] = field(default_factory=deque)   # ostatnie ramki koguta


class TemporalFilter:
    """Histereza on/off dla każdego tracka kandydata."""

    def __init__(self, params: dict[str, Any], fps: float) -> None:
        self.on_frames = seconds_to_frames(params["on_delay_s"], fps)
        self.off_frames = seconds_to_frames(params["off_delay_s"], fps)
        self.lightbar_frames = seconds_to_frames(params["lightbar_memory_s"], fps)
        self.states: dict[int, TrackState] = {}

    def update(self, decisions: list[Decision], frame_id: int) -> list[Decision]:
        """Przyjmuje decyzje z bieżącej klatki, zwraca decyzje tracków z AKTYWNYM alarmem."""
        for d in decisions:
            if d.alarm and d.candidate.track_id is not None:
                self._confirm(d.candidate.track_id, d, frame_id)
        self._expire(frame_id)
        return [self._with_full_lightbar(s) for s in self.states.values() if s.active]

    def _confirm(self, track_id: int, decision: Decision, frame_id: int) -> None:
        state = self.states.get(track_id)
        if state is None:
            state = self.states[track_id] = TrackState(frame_id, frame_id, decision)
        state.last_confirm, state.last_decision = frame_id, decision
        if decision.lightbar_box is not None:
            state.lightbars.append((frame_id, decision.lightbar_box))
        while state.lightbars and frame_id - state.lightbars[0][0] > self.lightbar_frames:
            state.lightbars.popleft()
        if frame_id - state.streak_start + 1 >= self.on_frames:
            state.active = True

    @staticmethod
    def _with_full_lightbar(state: TrackState) -> Decision:
        """Światła migają naprzemiennie – lightbar = suma ramek z ostatnich `lightbar_memory_s`."""
        if not state.lightbars:
            return state.last_decision
        full = state.lightbars[0][1]
        for _, box in state.lightbars:
            full = full.union(box)
        return replace(state.last_decision, lightbar_box=full)

    def _expire(self, frame_id: int) -> None:
        """Usuwa tracki bez potwierdzenia dłużej niż off_delay (wyłącza ich alarm)."""
        for tid in [t for t, s in self.states.items() if frame_id - s.last_confirm >= self.off_frames]:
            del self.states[tid]


def group_into_vehicles(active: list[Decision], iou_threshold: float = 0.3) -> list[EmergencyVehicle]:
    """Kilka plam jednego koguta (np. czerwona + niebieska) -> jeden pojazd w wyniku."""
    vehicles: list[EmergencyVehicle] = []
    for d in sorted(active, key=lambda x: x.confidence, reverse=True):
        same = next((v for v in vehicles if v.box.iou(d.vehicle_box) >= iou_threshold
                     or v.box.contains_point(*d.candidate.box.center)), None)
        if same is None:
            vehicles.append(EmergencyVehicle(d.confidence, d.vehicle_box, d.lightbar_box,
                                             d.candidate.track_id, d.vehicle_detected))
        elif d.lightbar_box is not None:
            same.lightbar_box = d.lightbar_box if same.lightbar_box is None else same.lightbar_box.union(
                d.lightbar_box)
    return vehicles
