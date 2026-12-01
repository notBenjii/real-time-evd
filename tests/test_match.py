"""Testy dopasowania kandydat <-> pojazd po rolach klas."""
from src.fusion.match import (ClassRoles, estimate_vehicle_box, find_lightbar, find_vehicle,
                              in_vehicle_top, is_suppressed)
from src.types import Box, VehicleDetection

MATCH = {"top_fraction": 0.4, "margin_above_frac": 0.25, "margin_side_frac": 0.05, "lightbar_margin_frac": 0.5}
ROLES = ClassRoles({"roles": {"vehicle": ["siren_vehicle", "car"], "lightbar": ["lightbar"],
                              "suppress": ["traffic_light"]}})
VEHICLE = Box(100, 100, 300, 200)


def det(box, name, conf=0.8):
    return VehicleDetection(box=box, class_name=name, confidence=conf)


def test_beacon_on_roof_matches():
    assert in_vehicle_top(Box(190, 95, 210, 105), VEHICLE, MATCH)      # tuż nad krawędzią
    assert in_vehicle_top(Box(190, 120, 210, 130), VEHICLE, MATCH)     # górne 40%


def test_beacon_low_or_aside_does_not_match():
    assert not in_vehicle_top(Box(190, 180, 210, 190), VEHICLE, MATCH)  # dół = światła stopu
    assert not in_vehicle_top(Box(400, 110, 410, 120), VEHICLE, MATCH)  # obok pojazdu
    assert not in_vehicle_top(Box(190, 40, 210, 50), VEHICLE, MATCH)    # wysoko nad = latarnia


def test_find_vehicle_uses_only_vehicle_role():
    beacon = Box(190, 105, 210, 112)
    dets = [det(VEHICLE, "traffic_light", 0.99), det(VEHICLE, "car", 0.5),
            det(VEHICLE, "siren_vehicle", 0.7), det(VEHICLE, "unknown", 0.9)]
    assert find_vehicle(beacon, dets, ROLES, MATCH).class_name == "siren_vehicle"
    assert find_vehicle(beacon, [det(VEHICLE, "traffic_light")], ROLES, MATCH) is None


def test_lightbar_and_suppress_roles():
    beacon = Box(190, 105, 210, 112)
    assert find_lightbar(beacon, [det(Box(180, 100, 220, 115), "lightbar")], ROLES, MATCH) is not None
    assert find_lightbar(beacon, [det(Box(180, 100, 220, 115), "car")], ROLES, MATCH) is None
    assert is_suppressed(beacon, [det(Box(185, 90, 215, 130), "traffic_light")], ROLES)
    assert not is_suppressed(beacon, [det(Box(185, 90, 215, 130), "car")], ROLES)


def test_empty_roles_are_fine():
    roles = ClassRoles({"roles": {"vehicle": ["siren_vehicle"]}})   # brak lightbar/suppress
    assert find_lightbar(Box(0, 0, 1, 1), [det(Box(0, 0, 1, 1), "x")], roles, MATCH) is None


def test_fallback_box_below_beacon():
    box = estimate_vehicle_box(Box(100, 50, 120, 56), {"width_mult": 4, "height_mult": 5}, 640, 360)
    assert box == Box(70, 50, 150, 150)
