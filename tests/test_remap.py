"""Testy przemapowania klas (wiele źródłowych -> wiele docelowych, drop, brak opisu = błąd)."""
import pytest

from src.data.remap import UnmappedClassError, build_id_map, load_class_map, remap_dataset, remap_lines

TARGET = {0: "siren_vehicle", 1: "lightbar"}
SOURCE_NAMES = {0: "emergency_car", 1: "Siren_on", 2: "siren_off", 3: "Car"}
CFG = {"map": {"emergency_car": "siren_vehicle", "Siren_on": "lightbar", "siren_off": "lightbar"},
       "drop": ["Car"]}


def test_many_to_many_and_drop():
    id_map = build_id_map(SOURCE_NAMES, CFG, TARGET)
    assert id_map == {0: 0, 1: 1, 2: 1, 3: None}
    lines, stats = remap_lines(["0 .5 .5 .2 .2", "1 .5 .1 .05 .02", "2 .4 .1 .05 .02", "3 .1 .1 .1 .1", ""],
                               id_map)
    assert lines == ["0 .5 .5 .2 .2", "1 .5 .1 .05 .02", "1 .4 .1 .05 .02"]
    assert stats["usunięte"] == 1 and stats["klasa_1"] == 2


def test_undescribed_class_is_error():
    with pytest.raises(UnmappedClassError, match="Truck"):
        build_id_map({**SOURCE_NAMES, 4: "Truck"}, CFG, TARGET)


def test_unknown_target_class_is_error():
    with pytest.raises(ValueError, match="traffic_light"):
        build_id_map({0: "x"}, {"map": {"x": "traffic_light"}}, TARGET)


def test_remap_dataset_on_disk(tmp_path):
    src = tmp_path / "raw"
    (src / "train/labels").mkdir(parents=True)
    (src / "train/images").mkdir(parents=True)
    (src / "data.yaml").write_text("names: [emergency_car, Siren_on, siren_off, Car]\n")
    (src / "train/labels/a.txt").write_text("0 .5 .5 .2 .2\n3 .1 .1 .1 .1\n")
    (src / "train/images/a.jpg").write_bytes(b"jpg")
    class_map = {"target_classes": TARGET, "sources": {"s": CFG}}
    stats = remap_dataset(src, "s", tmp_path / "out", class_map)
    assert (tmp_path / "out/train/labels/a.txt").read_text() == "0 .5 .5 .2 .2\n"
    assert (tmp_path / "out/train/images/a.jpg").exists() and stats["usunięte"] == 1


def test_project_class_map_is_consistent():
    class_map = load_class_map()
    targets = set(class_map["target_classes"].values())
    assert targets == {"siren_vehicle", "lightbar"}
    for name, cfg in class_map["sources"].items():
        assert set((cfg.get("map") or {}).values()) <= targets, name
        assert "roboflow" in cfg, name
