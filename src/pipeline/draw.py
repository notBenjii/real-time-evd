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


# Tryb „wyjaśnij” (output.draw.explain): co system uważa za kogut i dlaczego.
SHORT_REASONS = {"cechy: NO": "cechy migania", "suppress": "sygnalizator", "UNSURE: brak pojazdu": "brak pojazdu",
                 "YES: weto detektora": "weto: brak pojazdu", "brak koguta (require_lightbar)": "brak koguta",
                 "brak pojazdu (fallback niedozwolony)": "brak pojazdu (dzień)", "filtr LED/PWM": "filtr LED"}


def explain_color(d: Decision, colors: dict[str, Any]) -> tuple:
    """Czerwony = alarm, żółty = odrzucony po weryfikacji, szary = odrzucony od razu (cechy)."""
    if d.alarm:
        return tuple(colors["explain_alarm"])
    return tuple(colors["explain_no"] if d.zone.value == "NO" else colors["explain_rejected"])


def explain_label(d: Decision) -> str:
    """Np. „0.62 blue 3.8Hz -> brak koguta” albo „0.91 red 4.0Hz -> KOGUT”."""
    f = d.candidate.features
    hz = f"{f.frequency_hz:.1f}Hz" if f.frequency_hz else "?Hz"
    verdict = "KOGUT" if d.alarm else SHORT_REASONS.get(d.reason, d.reason)[:22]
    return f"{d.feature_score:.2f} {f.color or '?'} {hz} -> {verdict}"


def draw_explained(frame: np.ndarray, decisions: list[Decision], cfg: dict[str, Any]) -> None:
    """Każdy kandydat części A z kolorem werdyktu, pewnością, kolorem światła, Hz i powodem."""
    for d in sorted(decisions, key=lambda x: x.alarm):          # alarmy rysowane na wierzchu
        box = d.candidate.box.expand(0.3, 0.3, 0.3, 0.3)       # trochę większa – widać samą plamę
        rect(frame, box, explain_color(d, cfg["colors"]), 2 if d.alarm else 1, explain_label(d))


def draw_explain_legend(frame: np.ndarray, cfg: dict[str, Any]) -> None:
    """Legenda trybu „wyjaśnij” w prawym górnym rogu."""
    c = cfg["colors"]
    items = [("KOGUT – alarm", c["explain_alarm"]), ("odrzucony po weryfikacji", c["explain_rejected"]),
             ("odrzucony: cechy migania", c["explain_no"]), ("model kogutów (lightbar)", c["lightbar"])]
    x0, y0 = frame.shape[1] - 250, 40
    cv2.rectangle(frame, (x0 - 8, y0 - 6), (frame.shape[1] - 6, y0 + 22 * len(items)), (0, 0, 0), -1)
    for i, (text, color) in enumerate(items):
        y = y0 + 22 * i
        cv2.rectangle(frame, (x0, y + 2), (x0 + 14, y + 14), tuple(color), -1)
        cv2.putText(frame, text, (x0 + 22, y + 14), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


VLM_LABEL = {True: " VLM:tak", False: " VLM:nie", None: ""}


def draw_vehicles(frame: np.ndarray, vehicles: list[EmergencyVehicle], cfg: dict[str, Any],
                  retracted: list[EmergencyVehicle] | None = None) -> None:
    """Alarmy: pojazd (gruba czerwona ramka) + kogut; wycofane przez VLM – cienka szara ramka."""
    for v in vehicles:
        rect(frame, v.box, tuple(cfg["colors"]["alarm"]), 3,
             f"EMERGENCY {v.confidence:.2f}{VLM_LABEL[v.vlm_verdict]}")
        if v.lightbar_box is not None:
            rect(frame, v.lightbar_box, tuple(cfg["colors"]["lightbar"]), 2)
    for v in retracted or []:
        rect(frame, v.box, tuple(cfg["colors"]["suppress"]), 1, "wycofany przez VLM")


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
    explain = cfg.get("explain", False)
    draw_detections(frame, detections, roles, {**cfg, "show_classes": cfg["show_classes"] + ["lightbar"]}
                    if explain else cfg)
    if explain:
        draw_explained(frame, decisions, cfg)
    elif cfg["show_candidates"]:
        draw_candidates(frame, decisions, cfg)
    draw_vehicles(frame, result.vehicles, cfg, result.debug.get("vlm_retracted"))
    draw_status(frame, result, fps)
    if result.emergency_active and cfg["alarm_banner"]:
        draw_alarm_banner(frame)
    if explain:
        draw_explain_legend(frame, cfg)
    return frame
