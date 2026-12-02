"""siren_vehicle liczy się jako pojazd tylko z potwierdzeniem przez model ogólny (COCO car/bus/truck).

Detekcje z prawdziwych klatek (preset demo, modele models-2026-12-01b), gdzie sam siren_vehicle
dawał fałszywy alarm: halucynacja na drodze z maską auta, na trawniku i na całym wycinku ze ścianą.
"""
from src.config import load_config
from src.fusion.match import ClassRoles, confirmed_vehicles, find_vehicle, is_confirmed
from src.types import Box, VehicleDetection

CFG = load_config()
MATCH = CFG["match"]
# Mechanizm testujemy z siren_vehicle w roli pojazdu – niezależnie od tego, czy config go teraz używa
# (od 2026-12-01 classes.roles.vehicle = tylko COCO, więc potwierdzanie jest uśpione).
ROLES = ClassRoles({**CFG["classes"], "roles": {**CFG["classes"]["roles"],
                                                "vehicle": ["siren_vehicle", "car", "bus", "truck"]}})


def det(name, conf, *box):
    return VehicleDetection(Box(*box), name, conf)


# lIIDIowmP3g 2:36.8, pełna klatka: siren_vehicle na drodze + masce, COCO widzi tylko małe auto w oddali
ROAD = [det("siren_vehicle", 0.38, 292, 348, 1910, 1080), det("car", 0.26, 764, 609, 834, 672)]
# vJZZnCL6aNE 0:51.8, pełna klatka: siren_vehicle na trawniku, COCO – dwa auta na drodze
GRASS = [det("siren_vehicle", 0.49, 1249, 0, 1914, 1080), det("car", 0.74, 1070, 420, 1180, 491),
         det("car", 0.57, 1186, 416, 1229, 449)]
# lIIDIowmP3g 0:32.8, wycinek [1535,192,1697,354] na ścianie: siren_vehicle = cały wycinek, COCO nic
WALL_CROP = [det("siren_vehicle", 0.70, 1534, 189, 1697, 352)]
# vSa-U9HB9Tw 0:18.3, pełna klatka: karetka z włączonymi światłami tuż przed nami – COCO widzi ją
# jako ciężarówkę o tym samym zasięgu (0:18.6: jako autobus)
AMBULANCE = [det("siren_vehicle", 0.87, 213, 346, 898, 1013), det("truck", 0.69, 216, 395, 899, 1032),
             det("car", 0.86, 0, 646, 266, 966)]


def test_hallucinated_specialist_boxes_are_not_vehicles():
    for detections in (ROAD, GRASS, WALL_CROP):
        assert [d.class_name for d in confirmed_vehicles(detections, ROLES, MATCH)] == \
            [d.class_name for d in detections if d.class_name != "siren_vehicle"]


def test_beacon_on_hallucination_finds_no_vehicle():
    beacon = Box(1582.6, 162.0, 1597.2, 184.0)      # plama z 2:36.8 – „nad dachem” halucynacji
    assert find_vehicle(beacon, ROAD, ROLES, MATCH) is None
    assert find_vehicle(Box(1604.5, 231.1, 1627.5, 244.9), WALL_CROP, ROLES, MATCH) is None


def test_real_ambulance_confirmed_and_general_classes_need_nothing():
    assert is_confirmed(AMBULANCE[0], AMBULANCE, MATCH)
    beacon = Box(520, 350, 600, 372)                  # kogut na dachu karetki
    assert find_vehicle(beacon, AMBULANCE, ROLES, MATCH).class_name == "siren_vehicle"
    assert is_confirmed(GRASS[1], GRASS, MATCH)       # zwykłe auto COCO – bez potwierdzania


def test_confirmation_can_be_disabled():
    assert is_confirmed(ROAD[0], ROAD, {**MATCH, "confirm_classes": []})


# lIIDIowmP3g 0:32.8, pełna klatka: halucynacja na ścianie, w której środku jest PRAWDZIWE auto COCO
WALL_FULL = [det("siren_vehicle", 0.5, 754, 0, 1920, 1080), det("car", 0.88, 1320, 507, 1655, 710)]
# vSa-U9HB9Tw 2:38.4, noc: karetka ze światłami – COCO widzi tylko oświetloną dolną część
NIGHT_FIRST = [det("siren_vehicle", 0.25, 914, 379, 1451, 699), det("car", 0.33, 1186, 535, 1437, 708)]
# 2:39.0 – ta sama karetka, COCO widzi już tylko mały fragment (sam nie potwierdziłby)
NIGHT_LATER = [det("siren_vehicle", 0.43, 849, 439, 1319, 676), det("car", 0.29, 1227, 531, 1323, 638)]


def test_partial_night_view_confirms_but_small_car_inside_hallucination_does_not():
    assert is_confirmed(NIGHT_FIRST[0], NIGHT_FIRST, MATCH)      # ~25% ramki, prawie cała wewnątrz
    assert not is_confirmed(WALL_FULL[0], WALL_FULL, MATCH)      # auto = ~5% ramki „pojazdu”
    assert not is_confirmed(NIGHT_LATER[0], NIGHT_LATER, MATCH)  # za mały fragment bez pamięci


def test_episode_memory_keeps_confirmed_vehicle_and_never_seeds_hallucinations():
    from src.fusion.match import VehicleMemory
    memory, beacon = VehicleMemory(window_frames=30), Box(1180, 395, 1220, 410)
    first = find_vehicle(beacon, NIGHT_FIRST, ROLES, MATCH, memory.recall(7, 0))
    memory.remember(7, 0, first.box)
    later = find_vehicle(Box(1080, 440, 1120, 452), NIGHT_LATER, ROLES, MATCH, memory.recall(7, 18))
    assert later is not None and later.class_name == "siren_vehicle"        # bez nowego potwierdzenia
    assert memory.recall(7, 18 + 31) is None                                 # wygasło
    wall_beacon = Box(1604.5, 231.1, 1627.5, 244.9)
    assert find_vehicle(wall_beacon, WALL_FULL, ROLES, MATCH, memory.recall(9, 0)) is None


def test_night_trusts_specialist_day_and_unknown_require_confirmation():
    from src.fusion.match import needs_confirmation
    assert needs_confirmation("day", MATCH) and needs_confirmation("dusk", MATCH) and needs_confirmation(None, MATCH)
    assert not needs_confirmation("night", MATCH)
    # vSa-U9HB9Tw 1:47.6, noc: radiowóz w poświacie stroboskopów – siren_vehicle = cały wycinek, COCO nic
    police = [det("siren_vehicle", 0.6, 845, 520, 1008, 682)]
    beacon = Box(915, 540, 935, 552)
    assert find_vehicle(beacon, police, ROLES, MATCH, require_confirmation=False) is not None
    assert find_vehicle(beacon, police, ROLES, MATCH, require_confirmation=True) is None
