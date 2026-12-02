"""Zbiór wycinków pod model koguta: geometria jak w runtime, etykiety względem wycinka, negatywy."""
import cv2
import numpy as np

from src.config import load_config, merge_overrides
from src.data.make_roi_dataset import labels_in_crop, make_roi_dataset
from src.types import Box

# Bez wycinków z filmów na dysku (mine_negatives / mine_positives) – tylko wycinki z danych testu.
CFG = merge_overrides(load_config(), {"train.lightbar.roi_dataset.hard_negatives": None,
                                    "train.lightbar.roi_dataset.video_positives": None})


def test_labels_relative_to_crop_and_min_visible():
    crop = Box(100, 100, 200, 200)
    lines = labels_in_crop([Box(120, 110, 160, 130), Box(190, 190, 260, 260)], crop, 0.4)
    assert lines == ["0 0.400000 0.200000 0.400000 0.200000"]          # druga widoczna w < 40%


def test_make_roi_dataset(tmp_path):
    src = tmp_path / "lightbar"
    for split in ("train", "val", "test"):
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
    image = np.full((720, 1280, 3), 50, np.uint8)
    cv2.imwrite(str(src / "train/images/a.jpg"), image)
    (src / "train/labels/a.txt").write_text("0 0.5 0.3 0.06 0.02\n")   # kogut 77x14 px
    counts = make_roi_dataset(src, tmp_path / "roi", CFG)
    p = CFG["train"]["lightbar"]["roi_dataset"]
    assert counts["train"] == p["crops_per_box"] + p["negatives_per_image"]
    labels = sorted((tmp_path / "roi/train/labels").glob("*.txt"))
    positives = [f for f in labels if f.read_text().strip()]
    assert len(positives) == p["crops_per_box"]
    for f in positives:
        crop = cv2.imread(str(tmp_path / "roi/train/images" / (f.stem + ".jpg")))
        assert crop.shape[0] >= CFG["detector"]["models"]["lightbar_model"]["roi"]["min_roi_fraction"] * 720 - 1
    assert "lightbar" in (tmp_path / "roi/data.yaml").read_text()
