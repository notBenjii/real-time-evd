"""Dopasowanie kandydatów (migające plamy) do ramek z detektora – wyłącznie po ROLACH klas.

Role (config.yaml → classes.roles):
  vehicle  – pojazd, do którego przypinamy kogut (box_2d),
  lightbar – sam kogut (lightbar_box_2d + dodatkowe potwierdzenie),
  suppress – np. sygnalizator; kandydat w takiej ramce jest odrzucany.
"""
from __future__ import annotations

from typing import Any

from src.types import Box, VehicleDetection

ROLES = ("vehicle", "lightbar", "suppress")


class ClassRoles:
    """Odpowiada na pytanie „jaką rolę ma klasa o tej nazwie?”."""

    def __init__(self, classes_cfg: dict[str, Any]) -> None:
        roles = classes_cfg.get("roles", {})
        self._members = {role: set(roles.get(role) or []) for role in ROLES}

    def has_role(self, detection: VehicleDetection, role: str) -> bool:
        return detection.class_name in self._members[role]

    def filter(self, detections: list[VehicleDetection], role: str) -> list[VehicleDetection]:
        return [d for d in detections if self.has_role(d, role)]


def in_vehicle_top(beacon: Box, vehicle: Box, params: dict[str, Any]) -> bool:
    """Czy środek koguta leży w górnej części pojazdu (albo tuż nad nią)?"""
    cx, cy = beacon.center
    side = params["margin_side_frac"] * vehicle.width
    top = vehicle.y_min - params["margin_above_frac"] * vehicle.height
    bottom = vehicle.y_min + params["top_fraction"] * vehicle.height
    return vehicle.x_min - side <= cx <= vehicle.x_max + side and top <= cy <= bottom


def find_vehicle(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles,
                 params: dict[str, Any]) -> VehicleDetection | None:
    """Najpewniejszy pojazd (rola vehicle), na którego dachu leży kogut; None gdy brak."""
    matching = [d for d in roles.filter(detections, "vehicle") if in_vehicle_top(beacon, d.box, params)]
    return max(matching, key=lambda d: d.confidence, default=None)


def find_lightbar(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles,
                  params: dict[str, Any]) -> VehicleDetection | None:
    """Wykryty kogut (rola lightbar), który pokrywa się z migającą plamą (z marginesem na poświatę)."""
    m = params["lightbar_margin_frac"]
    halo = beacon.expand(m, m, m, m)
    overlapping = [d for d in roles.filter(detections, "lightbar") if d.box.intersection(halo) > 0]
    return max(overlapping, key=lambda d: d.confidence, default=None)


def find_containing_vehicle(beacon: Box, detections: list[VehicleDetection],
                            roles: ClassRoles) -> VehicleDetection | None:
    """Pojazd (rola vehicle), w którego ramce leży plama – gdziekolwiek, nie tylko na dachu."""
    inside = [d for d in roles.filter(detections, "vehicle") if d.box.contains_point(*beacon.center)]
    return max(inside, key=lambda d: d.confidence, default=None)


def is_suppressed(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles) -> bool:
    """Czy plama leży w ramce klasy wygaszającej (np. sygnalizacja świetlna)?"""
    return any(d.box.contains_point(*beacon.center) for d in roles.filter(detections, "suppress"))


def estimate_vehicle_box(beacon: Box, params: dict[str, Any], frame_w: int, frame_h: int) -> Box:
    """Fallback (noc, pojazd niewidoczny): szacuje ramkę pojazdu z ramki koguta."""
    cx, _ = beacon.center
    width = params["width_mult"] * beacon.width
    height = params["height_mult"] * beacon.width
    return Box(cx - width / 2, beacon.y_min, cx + width / 2, beacon.y_min + height).clip(frame_w, frame_h)
