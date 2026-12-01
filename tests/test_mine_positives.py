"""Koguty z naszych filmów: tylko plamy w odcinkach z kogutem, wycinek jak w runtime, etykiety YOLO."""
import json

import cv2
import numpy as np

from scripts.mine_positives import blob_frames, crop_for, yolo_line
from src.config import load_config
from src.data.make_roi_dataset import add_mined
from src.eval.labels import Interval, VideoLabels
from src.types import Box


def test_blob_frames_only_inside_intervals(tmp_path):
    debug = tmp_path / "debug.jsonl"
    cand = [{"box": [10, 10, 20, 20], "feature_score": 0.2}, {"box": [50, 50, 60, 60], "feature_score": 0.9},
            {"box": [90, 90, 99, 99], "feature_score": 0.5}]
    rows = [{"frame_id": i, "timestamp_s": i / 10, "candidates": cand} for i in range(40)]
    debug.write_text("\n".join(json.dumps(r) for r in rows))
    labels = VideoLabels("a.mp4", "positive", [Interval(1.0, 2.0)])
    picks = blob_frames(debug, labels, fps=10, min_gap_s=0.5, per_frame=2)
    assert sorted(picks) == [10, 15, 20]                                    # 1.0–2.0 s, co 0.5 s
    assert picks[10] == [Box(50, 50, 60, 60), Box(90, 90, 99, 99)]         # dwie najlepsze wg cech


def test_crop_and_label_relative_to_crop():
    roi = load_config()["detector"]["models"]["lightbar_model"]["roi"]
    frame = np.zeros((720, 1280, 3), np.uint8)
    crop, local = crop_for(Box(600, 300, 640, 312), frame, roi)
    assert crop.x_min <= 600 and crop.x_max >= 640 and local.width == 40 and local.height == 12
    w, h = int(crop.width), int(crop.height)
    cls, cx, cy, bw, bh = yolo_line(local, w, h).split()
    assert cls == "0" and 0 < float(cx) < 1 and abs(float(bw) - 40 / w) < 1e-4


def test_add_mined_keeps_labels_and_repeats(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for d in (src / "images", src / "labels", dst / "images", dst / "labels"):
        d.mkdir(parents=True)
    cv2.imwrite(str(src / "images/a.jpg"), np.zeros((32, 32, 3), np.uint8))
    (src / "labels/a.txt").write_text("0 0.5 0.5 0.2 0.1\n")
    assert add_mined(src, dst, "vidpos", repeat=2) == 2
    labels = sorted((dst / "labels").glob("*.txt"))
    assert [f.read_text() for f in labels] == ["0 0.5 0.5 0.2 0.1\n"] * 2
