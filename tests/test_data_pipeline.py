"""Ścieżka danych na mini-zbiorze: merge (podziały, oversampling, audyt) -> dedup -> audyt."""
import cv2
import numpy as np

from scripts.audit_dataset import audit
from scripts.dedup import dedup_dataset, min_distances
from src.data.merge import merge_model


def scene(seed: int) -> np.ndarray:
    """Losowa, wyraźnie różna scena (pHash musi je rozróżnić)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (8, 8, 3), np.uint8)
    return cv2.resize(small, (256, 256), interpolation=cv2.INTER_NEAREST)


def add(root, source, subset, stem, image, labels):
    (root / source / subset / "images").mkdir(parents=True, exist_ok=True)
    (root / source / subset / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / source / subset / "images" / f"{stem}.jpg"), image)
    (root / source / subset / "labels" / f"{stem}.txt").write_text(labels)


CLASS_MAP = {
    "models": {"vehicle": {0: "siren_vehicle"}},
    "merge": {"oversample": {"dashcam": 3, "web": 1}, "val_from": "valid", "dedup_max_distance": 6,
              "bad_box_policy": "drop_box"},
    "sources": {"web_train": {"model": "vehicle", "split": "train", "domain": "web"},
                "cam_train": {"model": "vehicle", "split": "train", "domain": "dashcam"},
                "web_test": {"model": "vehicle", "split": "test", "domain": "web"}},
}


def build(tmp_path):
    remapped, bad = tmp_path / "remapped", tmp_path / "bad"
    add(remapped, "web_train", "train", "a", scene(1), "0 .5 .5 .2 .2\n0 .2 .2 .1 .1\n")
    add(remapped, "web_train", "train", "b", scene(2), "0 .5 .5 .2 .2\n")
    add(remapped, "web_train", "valid", "c", scene(3), "0 .5 .5 .2 .2\n")
    add(remapped, "cam_train", "train", "d", scene(4), "0 .5 .5 .2 .2\n")
    add(remapped, "web_test", "test", "dup", cv2.GaussianBlur(scene(1), (3, 3), 0), "0 .5 .5 .2 .2\n")
    add(remapped, "web_test", "test", "new", scene(5), "0 .5 .5 .2 .2\n")
    bad.mkdir()
    (bad / "web_train.txt").write_text("train/a#1   // pojazd bez widocznego koguta\ntrain/b\n")
    return merge_model("vehicle", CLASS_MAP, tmp_path / "datasets", remapped, bad)


def names(root, split):
    return sorted(p.stem for p in (root / split / "images").glob("*"))


def test_merge_splits_oversampling_and_audit_removals(tmp_path):
    root = build(tmp_path)
    assert names(root, "train") == ["cam_train__train__d", "cam_train__train__d__r1", "cam_train__train__d__r2",
                                    "web_train__train__a"]                     # b usunięte, dashcam x3
    assert names(root, "val") == ["web_train__valid__c"] and len(names(root, "test")) == 2
    assert (root / "train/labels/web_train__train__a.txt").read_text() == "0 .5 .5 .2 .2\n"   # ramka #1 usunięta
    assert "names" in (root / "data.yaml").read_text()


def test_dedup_removes_near_duplicates_from_test_only(tmp_path):
    root = build(tmp_path)
    removed = dedup_dataset(root, max_distance=6)
    assert removed == {"test": 1, "val": 0}
    assert names(root, "test") == ["web_test__test__new"]
    assert not (root / "test/labels/web_test__test__dup.txt").exists()
    assert len(names(root, "train")) == 4                                      # train nietknięty


def test_hamming_distance():
    a = np.array([0b1011], dtype=np.uint64)
    assert min_distances(a, np.array([0b0011, 0xFF], dtype=np.uint64))[0] == 1


def test_audit_pages(tmp_path):
    build(tmp_path)                                    # audyt robimy na źródle PRZED scaleniem
    assert audit(tmp_path / "remapped" / "web_train", {0: "siren_vehicle"}, tmp_path / "audit", "web_train") == 4
    assert (tmp_path / "audit" / "siren_vehicle_001.jpg").exists()


def test_holdout_split_is_deterministic():
    from src.data.merge import target_split
    cfg = {"split": "train", "holdout": {"val": 0.2, "test": 0.1}}
    splits = [target_split(cfg, "train", "valid", f"img{i}") for i in range(1000)]
    assert splits == [target_split(cfg, "train", "valid", f"img{i}") for i in range(1000)]
    assert 0.07 < splits.count("test") / 1000 < 0.13 and 0.16 < splits.count("val") / 1000 < 0.24
    assert target_split({"split": "train", "val_from": None}, "valid", "valid", "x") == "train"
