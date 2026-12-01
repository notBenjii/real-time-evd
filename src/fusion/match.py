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


def corroborates(general: Box, specialist: Box, params: dict[str, Any]) -> bool:
    """Czy ramka modelu ogólnego pokazuje TEN SAM pojazd co ramka specjalisty?

    Tak, gdy ramki się pokrywają (IoU) albo – częściowa widoczność, np. w nocy COCO widzi tylko
    oświetloną dolną część – ramka ogólna leży głównie wewnątrz specjalisty i zajmuje znaczną część
    jego pola (małe auto przypadkiem w środku halucynacji na pół kadru: za mały ułamek)."""
    if general.iou(specialist) >= params["confirm_iou"]:
        return True
    inside = general.intersection(specialist) / max(general.area, 1e-9)
    return inside >= params["confirm_inside_frac"] and general.area >= params["confirm_min_area_ratio"] * specialist.area


def is_confirmed(detection: VehicleDetection, detections: list[VehicleDetection],
                 params: dict[str, Any]) -> bool:
    """Klasy z `confirm_classes` (model specjalistyczny) liczą się tylko z potwierdzeniem przez ramkę
    klasy z `confirm_with` (model ogólny) – corroborates(). Pozostałe klasy – zawsze."""
    if detection.class_name not in (params.get("confirm_classes") or []):
        return True
    return any(other.class_name in params["confirm_with"] and corroborates(other.box, detection.box, params)
               for other in detections)


def confirmed_vehicles(detections: list[VehicleDetection], roles: ClassRoles,
                       params: dict[str, Any]) -> list[VehicleDetection]:
    """Pojazdy (rola vehicle), którym można wierzyć – wszędzie, gdzie kod pyta „czy tu jest pojazd”."""
    return [d for d in roles.filter(detections, "vehicle") if is_confirmed(d, detections, params)]


class VehicleMemory:
    """Potwierdzone pojazdy pod kogutami (raz na epizod): track_id koguta -> (klatka, ramka pojazdu).

    Model ogólny potwierdza pojazd przynajmniej raz; potem specjalista może go śledzić sam, dopóki
    ramka ma ten sam zasięg (IoU z zapamiętaną). Wpis wygasa po `window` klatkach bez dopasowania.
    """

    def __init__(self, window_frames: int) -> None:
        self.window = window_frames
        self.boxes: dict[int, tuple[int, Box]] = {}

    def recall(self, track_id: int | None, frame_id: int) -> Box | None:
        entry = self.boxes.get(track_id)
        if entry is None or frame_id - entry[0] > self.window:
            self.boxes.pop(track_id, None)
            return None
        return entry[1]

    def remember(self, track_id: int | None, frame_id: int, box: Box) -> None:
        if track_id is not None:
            self.boxes[track_id] = (frame_id, box)


def in_vehicle_top(beacon: Box, vehicle: Box, params: dict[str, Any]) -> bool:
    """Czy środek koguta leży w górnej części pojazdu (albo tuż nad nią)?"""
    cx, cy = beacon.center
    side = params["margin_side_frac"] * vehicle.width
    top = vehicle.y_min - params["margin_above_frac"] * vehicle.height
    bottom = vehicle.y_min + params["top_fraction"] * vehicle.height
    return vehicle.x_min - side <= cx <= vehicle.x_max + side and top <= cy <= bottom


def needs_confirmation(light_mode: str | None, params: dict[str, Any]) -> bool:
    """Potwierdzamy specjalistę tylko w trybach oświetlenia, w których model ogólny widzi pojazd."""
    modes = params.get("confirm_light_modes")
    return light_mode is None or modes is None or light_mode in modes


def find_vehicle(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles,
                 params: dict[str, Any], remembered: Box | None = None,
                 require_confirmation: bool = True) -> VehicleDetection | None:
    """Najpewniejszy pojazd (rola vehicle), na którego dachu leży kogut; None gdy brak.

    Gdy `require_confirmation`: pojazd musi być potwierdzony (is_confirmed) albo mieć ten sam zasięg
    co `remembered` – pojazd potwierdzony wcześniej w tym epizodzie pod tym kogutem (VehicleMemory)."""
    def trusted(d: VehicleDetection) -> bool:
        same = remembered is not None and d.box.iou(remembered) >= params.get("confirm_iou", 0.0)
        return not require_confirmation or same or is_confirmed(d, detections, params)
    matching = [d for d in roles.filter(detections, "vehicle") if in_vehicle_top(beacon, d.box, params) and trusted(d)]
    return max(matching, key=lambda d: d.confidence, default=None)


def find_lightbar(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles,
                  params: dict[str, Any]) -> VehicleDetection | None:
    """Wykryty kogut (rola lightbar), który pokrywa się z migającą plamą (z marginesem na poświatę)."""
    m = params["lightbar_margin_frac"]
    halo = beacon.expand(m, m, m, m)
    overlapping = [d for d in roles.filter(detections, "lightbar") if d.box.intersection(halo) > 0]
    return max(overlapping, key=lambda d: d.confidence, default=None)


def find_containing_vehicle(beacon: Box, detections: list[VehicleDetection], roles: ClassRoles,
                            params: dict[str, Any] | None = None) -> VehicleDetection | None:
    """Pojazd (rola vehicle, potwierdzony), w którego ramce leży plama – gdziekolwiek, nie tylko na dachu."""
    inside = [d for d in confirmed_vehicles(detections, roles, params or {}) if d.box.contains_point(*beacon.center)]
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
