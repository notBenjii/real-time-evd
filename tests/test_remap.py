"""Testy przemapowania klas (wiele -> jedna klasa modelu, drop, drop_others, keep_only, brak opisu = błąd)."""
import pytest

from src.data.remap import (UnmappedClassError, build_id_map, load_class_map, remap_dataset, remap_lines)

VEHICLE = {0: "siren_vehicle"}
LIGHTBAR = {0: "lightbar"}
NIGHT_NAMES = {0: "AMBULANCE", 1: "firetruck_off", 2: "car", 3: "Emer"}
NIGHT_CFG = {"model": "vehicle", "map": {"AMBULANCE": "siren_vehicle", "firetruck_off": "siren_vehicle"},
             "drop": ["car"], "drop_with_warning": ["Emer"]}


def test_many_source_classes_to_one_model_class():
    id_map = build_id_map(NIGHT_NAMES, NIGHT_CFG, VEHICLE)
    assert id_map == {0: 0, 1: 0, 2: None, 3: None}
    lines, stats = remap_lines(["0 .5 .5 .2 .2", "1 .5 .1 .05 .02", "2 .4 .1 .05 .02", "3 .1 .1 .1 .1", ""],
                               id_map)
    assert lines == ["0 .5 .5 .2 .2", "0 .5 .1 .05 .02"]
    assert stats["klasa_0"] == 2 and stats["usunięte_2"] == 1 and stats["usunięte_3"] == 1


def test_undescribed_class_is_error():
    with pytest.raises(UnmappedClassError, match="Truck"):
        build_id_map({**NIGHT_NAMES, 4: "Truck"}, NIGHT_CFG, VEHICLE)


def test_drop_others_allows_undescribed():
    id_map = build_id_map({0: "siren", 1: "Car", 2: "Person"}, {"map": {"siren": "lightbar"}, "drop_others": True},
                          LIGHTBAR)
    assert id_map == {0: 0, 1: None, 2: None}


def test_class_of_other_model_is_error():
    with pytest.raises(ValueError, match="lightbar"):
        build_id_map({0: "x"}, {"map": {"x": "lightbar"}}, VEHICLE)


def make_source(root, names, labels):
    for split, files in labels.items():
        (root / split / "labels").mkdir(parents=True)
        (root / split / "images").mkdir(parents=True)
        for stem, text in files.items():
            (root / split / "labels" / f"{stem}.txt").write_text(text)
            (root / split / "images" / f"{stem}.jpg").write_bytes(b"jpg")
    (root / "data.yaml").write_text(f"names: {names}\n")


def test_keep_only_images_with_and_warning(tmp_path, caplog):
    make_source(tmp_path / "raw", ["siren", "Car"], {"train": {"a": "0 .5 .1 .1 .05\n1 .5 .5 .3 .3\n",
                                                              "b": "1 .5 .5 .3 .3\n"}})
    class_map = {"models": {"lightbar": LIGHTBAR}, "sources": {"s": {
        "model": "lightbar", "map": {"siren": "lightbar"}, "drop_others": True, "keep_only_images_with": ["lightbar"]}}}
    stats = remap_dataset(tmp_path / "raw", "s", tmp_path / "out", class_map)
    assert (tmp_path / "out/train/labels/a.txt").read_text() == "0 .5 .1 .1 .05\n"
    assert not (tmp_path / "out/train/images/b.jpg").exists()          # brak koguta -> zdjęcie pominięte
    assert stats["zdjęcia"] == 1 and stats["zdjęcia_pominięte"] == 1


def test_drop_with_warning_logs(tmp_path, caplog):
    make_source(tmp_path / "raw", ["AMBULANCE", "firetruck_off", "car", "Emer"],
                {"valid": {"a": "0 .5 .5 .2 .2\n3 .1 .1 .1 .1\n"}})
    class_map = {"models": {"vehicle": VEHICLE}, "sources": {"night": NIGHT_CFG}}
    with caplog.at_level("WARNING"):
        remap_dataset(tmp_path / "raw", "night", tmp_path / "out", class_map)
    assert "Emer" in caplog.text and (tmp_path / "out/valid/images/a.jpg").exists()


def test_project_class_map_is_consistent():
    class_map = load_class_map()
    for name, cfg in class_map["sources"].items():
        targets = set(class_map["models"][cfg["model"]].values())
        assert set((cfg.get("map") or {}).values()) <= targets, name
        assert cfg["split"] in ("train", "test") and "domain" in cfg, name
        assert "roboflow" in cfg or cfg.get("local"), name


def test_polygon_labels_become_boxes():
    lines, _ = remap_lines(["0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6"], {0: 0})
    assert lines == ["0 0.300000 0.400000 0.400000 0.400000"]
