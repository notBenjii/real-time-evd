"""Testy letterboxa i dekodowania wyjścia YOLO (bez modelu)."""
import numpy as np
import pytest

from src.inference.yolo_postprocess import decode_yolo, letterbox
from src.types import Box


def test_letterbox_roundtrip():
    image = np.zeros((100, 200, 3), np.uint8)
    out, lb = letterbox(image, 320)
    assert out.shape == (320, 320, 3)
    assert lb.scale == pytest.approx(1.6) and lb.pad_x == 0 and lb.pad_y == 80
    assert lb.to_original(Box(0, 80, 320, 240)) == Box(0, 0, 200, 100)


def fake_output(boxes, num_classes=3):
    """boxes: lista (cx, cy, w, h, klasa, pewność) -> tablica (1, 4+nc, N)."""
    out = np.zeros((1, 4 + num_classes, len(boxes)), np.float32)
    for i, (cx, cy, w, h, cls, conf) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + cls, i] = conf
    return out


def test_decode_filters_classes_threshold_and_nms():
    out = fake_output([(50, 50, 20, 20, 0, 0.9), (51, 50, 20, 20, 0, 0.8),   # duplikat -> NMS
                       (51, 50, 20, 20, 1, 0.8),                              # inna klasa – zostaje
                       (200, 200, 10, 10, 2, 0.9),                            # klasa spoza listy
                       (100, 100, 10, 10, 0, 0.1)])                           # za niska pewność
    result = decode_yolo(out, 0.25, 0.45, allowed_ids={0, 1})
    assert sorted((cls, round(conf, 1)) for _, cls, conf in result) == [(0, 0.9), (1, 0.8)]
    box = next(b for b, cls, _ in result if cls == 0)
    assert box == Box(40, 40, 60, 60)


def test_decode_empty():
    assert decode_yolo(fake_output([(1, 1, 1, 1, 0, 0.1)]), 0.25, 0.45, {0}) == []
