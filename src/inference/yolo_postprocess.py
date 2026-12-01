"""Przygotowanie obrazu dla YOLO i dekodowanie jego wyjścia – bez zależności od OpenVINO.

Wyjście YOLO11 (detekcja): tablica (4 + liczba_klas, N): cx, cy, w, h, wyniki klas.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.types import Box

PAD_COLOR = (114, 114, 114)   # taki sam jak przy treningu Ultralytics


@dataclass
class Letterbox:
    """Jak przeskalowano obraz – potrzebne do przeliczenia ramek z powrotem."""

    scale: float
    pad_x: int
    pad_y: int

    def to_original(self, box: Box) -> Box:
        """Ramka z układu wejścia sieci -> układ obrazu przed letterboxem."""
        return Box((box.x_min - self.pad_x) / self.scale, (box.y_min - self.pad_y) / self.scale,
                   (box.x_max - self.pad_x) / self.scale, (box.y_max - self.pad_y) / self.scale)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Skaluje obraz z zachowaniem proporcji i dopełnia do kwadratu size x size."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    padded = cv2.copyMakeBorder(resized, pad_y, size - new_h - pad_y, pad_x, size - new_w - pad_x,
                                cv2.BORDER_CONSTANT, value=PAD_COLOR)
    return padded, Letterbox(scale, pad_x, pad_y)


def decode_yolo(output: np.ndarray, conf_threshold: float, nms_iou: float,
                allowed_ids: set[int]) -> list[tuple[Box, int, float]]:
    """Wyjście (4+nc, N) -> lista (ramka w układzie wejścia sieci, id klasy, pewność) po NMS."""
    output = output.reshape(output.shape[-2], output.shape[-1])   # (1, 4+nc, N) -> (4+nc, N)
    class_scores = output[4:]
    class_ids = class_scores.argmax(axis=0)
    confidences = class_scores[class_ids, np.arange(class_scores.shape[1])]
    keep = (confidences >= conf_threshold) & np.isin(class_ids, list(allowed_ids))
    if not keep.any():
        return []
    cx, cy, w, h = output[:4, keep]
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    ids, confs = class_ids[keep], confidences[keep]
    # NMS osobno per klasa: przesunięcie ramek o id klasy (standardowa sztuczka).
    shifted = xywh.copy()
    shifted[:, :2] += ids[:, None] * 10_000
    kept = cv2.dnn.NMSBoxes(shifted.tolist(), confs.tolist(), conf_threshold, nms_iou)
    return [(Box.from_xywh(*xywh[i]), int(ids[i]), float(confs[i])) for i in np.array(kept).flatten()]
