"""Adnotacje na klatce (OpenCV). Kolory per rola z config.yaml (output.draw.colors, BGR)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.fusion.cascade import Decision
from src.fusion.match import ClassRoles
from src.types import Box, EmergencyVehicle, FrameResult, VehicleDetection

FONT = cv2.FONT_HERSHEY_SIMPLEX


def rect(frame: np.ndarray, box: Box, color: tuple, thickness: int = 2, label: str = "") -> None:
    """Prostokąt z opcjonalnym podpisem nad nim."""
    x0, y0, x1, y1 = box.to_int()
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        cv2.rectangle(frame, (x0, max(0, y0 - th - 6)), (x0 + tw + 4, y0), color, -1)
        cv2.putText(frame, label, (x0 + 2, max(th, y0 - 4)), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections: list[VehicleDetection], roles: ClassRoles,
                    cfg: dict[str, Any]) -> None:
    """Ramki YOLO (cienkie) – tylko klasy wybrane w show_classes."""
    colors, visible = cfg["colors"], set(cfg["show_classes"])
    for d in detections:
        if d.class_name not in visible:
            continue
        role = next((r for r in ("suppress", "lightbar", "vehicle") if roles.has_role(d, r)), "vehicle")
        rect(frame, d.box, tuple(colors[role]), 1, f"{d.class_name} {d.confidence:.2f}")


def draw_candidates(frame: np.ndarray, decisions: list[Decision], cfg: dict[str, Any]) -> None:
    """Migające plamy z części A z ich strefą (NO/UNSURE/YES)."""
    for d in decisions:
        if d.alarm or cfg["show_rejected"]:
            rect(frame, d.candidate.box, tuple(cfg["colors"]["candidate"]), 1, d.zone.value)


def draw_vehicles(frame: np.ndarray, vehicles: list[EmergencyVehicle], cfg: dict[str, Any]) -> None:
    """Alarmy: pojazd (gruba czerwona ramka) + kogut."""
    for v in vehicles:
        rect(frame, v.box, tuple(cfg["colors"]["alarm"]), 3, f"EMERGENCY {v.confidence:.2f}")
        if v.lightbar_box is not None:
            rect(frame, v.lightbar_box, tuple(cfg["colors"]["lightbar"]), 2)


def draw_mask(frame: np.ndarray, mask: Any, color: tuple) -> None:
    """Zarys obszarów pomijanych (OSD, maska auta) – cienka linia, żeby nie zasłaniać obrazu."""
    if mask is None or mask.array is None or not mask.array.any():
        return
    contours, _ = cv2.findContours(mask.array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, color, 1, cv2.LINE_AA)


def draw_alarm_banner(frame: np.ndarray) -> None:
    """Duży znacznik EMERGENCY przy alarmie (widoczny z daleka na prezentacji)."""
    h, w = frame.shape[:2]
    scale = max(0.8, h / 500)
    (tw, th), _ = cv2.getTextSize("EMERGENCY", FONT, scale, max(2, int(scale * 2)))
    x, y = (w - tw) // 2, 30 + th + 16
    cv2.rectangle(frame, (x - 14, y - th - 12), (x + tw + 14, y + 12), (0, 0, 200), -1)
    cv2.putText(frame, "EMERGENCY", (x, y), FONT, scale, (255, 255, 255), max(2, int(scale * 2)), cv2.LINE_AA)


def draw_status(frame: np.ndarray, result: FrameResult, fps: float) -> None:
    """Pasek u góry: FPS całego pipeline'u + stan alarmu."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    status = "ALARM: pojazd uprzywilejowany" if result.emergency_active else "brak alarmu"
    color = (0, 0, 255) if result.emergency_active else (200, 200, 200)
    cv2.putText(frame, f"FPS {fps:5.1f}", (8, 21), FONT, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"t={result.timestamp_s:6.2f}s  {status}", (130, 21), FONT, 0.6, color, 2,
                cv2.LINE_AA)


def annotate(frame: np.ndarray, result: FrameResult, decisions: list[Decision],
             detections: list[VehicleDetection], roles: ClassRoles, fps: float,
             cfg: dict[str, Any]) -> np.ndarray:
    """Rysuje wszystko NA klatce (bez kopii) i ją zwraca."""
    if cfg["show_mask"]:
        draw_mask(frame, result.debug.get("static_mask"), tuple(cfg["colors"]["mask"]))
    draw_detections(frame, detections, roles, cfg)
    if cfg["show_candidates"]:
        draw_candidates(frame, decisions, cfg)
    draw_vehicles(frame, result.vehicles, cfg)
    draw_status(frame, result, fps)
    if result.emergency_active and cfg["alarm_banner"]:
        draw_alarm_banner(frame)
    return frame
