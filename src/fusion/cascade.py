"""Kaskada decyzyjna: od migającej plamy do alarmu „pojazd z aktywnym kogutem”.

Szybkość = punkty: sieć neuronowa uruchamia się TYLKO dla kandydatów,
których klasyfikator cech nie odrzucił (strefy UNSURE i YES).
Gdy nic nie miga – nie robimy nic kosztownego.

Najważniejsza funkcja: `decide()` – decyzja dla jednego kandydata.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from src.fusion.confidence import ConfidenceParts, compute_confidence
from src.fusion.feature_classifier import FeatureClassifier, Thresholds, Zone
from src.fusion.match import (ClassRoles, VehicleMemory, estimate_vehicle_box, find_containing_vehicle,
                              find_lightbar, find_vehicle, is_suppressed, needs_confirmation)
from src.types import BeaconCandidate, Box, VehicleDetection

# verify(kandydaci) -> {track_id: detekcje YOLO z wycinka wokół koguta}
Verifier = Callable[[list[BeaconCandidate]], dict[int, list[VehicleDetection]]]


@dataclass
class Decision:
    """Wynik kaskady dla jednego kandydata."""

    candidate: BeaconCandidate
    zone: Zone
    feature_score: float
    alarm: bool
    reason: str                              # krótki powód – widoczny w logach i na wideo
    vehicle_box: Box | None = None
    vehicle_detected: bool = False           # False = ramka z fallbacku
    lightbar_box: Box | None = None
    confidence: float = 0.0
    rules: list[str] = field(default_factory=list)   # reguły cech, które zadziałały (debug)
    yolo_source: str | None = None           # "roi" / "full_frame" / "cache" / None (bez YOLO)


@dataclass
class CascadeContext:
    """Wszystko, czego kaskada potrzebuje oprócz kandydatów (tworzone raz na film)."""

    classifier: FeatureClassifier
    roles: ClassRoles
    config: dict[str, Any]
    frame_w: int
    frame_h: int
    siren_heard: bool = False
    thresholds: Thresholds | None = None     # ustawiane przez run_cascade
    memory: VehicleMemory | None = None      # potwierdzone pojazdy pod kogutami (raz na epizod)
    frame_id: int = 0
    lightbar_seen: dict[int, int] = field(default_factory=dict)   # track_id -> ostatnia klatka z kogutem
    lightbar_hold_frames: int = 0            # tyle klatek potwierdzenie koguta „trzyma się” toru


@dataclass
class Funnel:
    """Lejek: ilu kandydatów przeszło przez każdy etap (do prezentacji)."""

    counts: Counter = field(default_factory=Counter)

    def add(self, stage: str, n: int = 1) -> None:
        self.counts[stage] += n


def decide(cand: BeaconCandidate, score: float, zone: Zone,
           detections: list[VehicleDetection] | None, ctx: CascadeContext) -> Decision:
    """Decyzja dla jednego kandydata. `detections` = None, gdy YOLO nie było uruchamiane."""
    cfg = ctx.config

    # --- Strefa NO: klasyfikator cech jest pewny, że to nie kogut. Koniec, bez sieci. ---
    if zone == Zone.NO:
        return Decision(cand, zone, score, alarm=False, reason="cechy: NO")

    # --- Wygaszanie: plama leży w ramce klasy suppress (np. sygnalizator). ---
    if detections and is_suppressed(cand.box, detections, ctx.roles):
        return Decision(cand, zone, score, alarm=False, reason="suppress")

    remembered = ctx.memory.recall(cand.track_id, ctx.frame_id) if ctx.memory else None
    confirm = needs_confirmation(cand.features.get("light_mode"), cfg["match"])
    vehicle = find_vehicle(cand.box, detections or [], ctx.roles, cfg["match"], remembered, confirm)
    if vehicle is not None and ctx.memory is not None:
        ctx.memory.remember(cand.track_id, ctx.frame_id, vehicle.box)
    lightbar = find_lightbar(cand.box, detections or [], ctx.roles, cfg["match"])
    if lightbar is not None and cand.track_id is not None:
        ctx.lightbar_seen[cand.track_id] = ctx.frame_id

    # --- Wymagany kogut: plama musi leżeć na wykrytym kogucie – teraz albo niedawno na tym torze
    #     (model koguta potwierdza go co kilka klatek: rozmycie, prześwietlenie, faza migania). ---
    confirmed = lightbar is not None or remembered_lightbar(cand.track_id, ctx)
    if cfg["cascade"]["require_lightbar"] and not confirmed:
        return Decision(cand, zone, score, alarm=False, reason="brak koguta (require_lightbar)")

    # --- Filtr LED/PWM: plama nisko na pojeździe / bardzo szybkie lub nieregularne miganie,
    #     a w pobliżu brak koguta -> obniżamy pewność (może spaść do NO). ---
    if detections is not None:
        host = find_containing_vehicle(cand.box, detections, ctx.roles, cfg["match"])
        score *= ctx.classifier.led_factor(cand, host.box if host else None, lightbar is not None)
        if ctx.thresholds is not None and score < ctx.thresholds.low:
            return Decision(cand, zone, score, alarm=False, reason="filtr LED/PWM")

    # --- Strefa UNSURE: alarm TYLKO, gdy detektor znalazł pojazd pod kogutem. ---
    if zone == Zone.UNSURE and vehicle is None:
        return Decision(cand, zone, score, alarm=False, reason="UNSURE: brak pojazdu")

    # --- Strefa YES: alarm. Detektor może zawetować, gdy wyraźnie nie ma pojazdu. ---
    vetoed = cfg["cascade"]["veto_enabled"] and detections is not None and vehicle is None
    if zone == Zone.YES and vetoed:
        return Decision(cand, zone, score, alarm=False, reason="YES: weto detektora")

    # --- Fallback: brak ramki pojazdu (noc, zasłonięty) -> szacujemy ją z koguta.
    #     Tylko w trybach oświetlenia z configu (domyślnie noc): w dzień pojazd powinien być widoczny. ---
    if vehicle is None and not fallback_allowed(cand, cfg["cascade"]["fallback_box"]):
        return Decision(cand, zone, score, alarm=False, reason="brak pojazdu (fallback niedozwolony)")
    vehicle_box = vehicle.box if vehicle else estimate_vehicle_box(
        cand.box, cfg["cascade"]["fallback_box"], ctx.frame_w, ctx.frame_h)

    parts = ConfidenceParts(score, vehicle.confidence if vehicle else None,
                            lightbar_found=confirmed, siren_heard=ctx.siren_heard,
                            lightbar_score=lightbar.confidence if lightbar else None)
    return Decision(cand, zone, score, alarm=True, reason=f"{zone.value}: alarm",
                    vehicle_box=vehicle_box, vehicle_detected=vehicle is not None,
                    lightbar_box=lightbar.box if lightbar else cand.box,
                    confidence=compute_confidence(parts, cfg["confidence"]))


def remembered_lightbar(track_id: int | None, ctx: CascadeContext) -> bool:
    """Czy na tym torze model koguta potwierdził koguta w ostatnich `lightbar_hold_frames` klatkach?"""
    seen = ctx.lightbar_seen.get(track_id) if track_id is not None else None
    return seen is not None and ctx.frame_id - seen <= ctx.lightbar_hold_frames


def fallback_allowed(cand: BeaconCandidate, params: dict[str, Any]) -> bool:
    """Czy wolno oszacować ramkę pojazdu z koguta? Zależy od trybu oświetlenia z części A."""
    if not params["enabled"]:
        return False
    light_mode = cand.features.get("light_mode")          # „night” / „dusk” / „day” (Pre-AI)
    if light_mode is None:
        return params["allow_unknown_light_mode"]
    return light_mode in params["only_in_light_modes"]


def needs_verification(zone: Zone, cfg: dict[str, Any]) -> bool:
    """Czy dla tej strefy uruchamiamy detektor pojazdów?"""
    verify_yes = cfg["cascade"]["verify_yes"] or cfg["cascade"]["require_lightbar"]
    return zone == Zone.UNSURE or (zone == Zone.YES and verify_yes)


def run_cascade(candidates: list[BeaconCandidate], thresholds: Thresholds, verify: Verifier,
                ctx: CascadeContext, funnel: Funnel) -> list[Decision]:
    """Kaskada dla wszystkich kandydatów klatki. Detektor wołany RAZ dla wszystkich (asynchronicznie)."""
    ctx.thresholds = thresholds
    scores = [ctx.classifier.score(c, ctx.frame_h) for c in candidates]
    zones = [thresholds.zone(s) for s in scores]
    to_verify = [c for c, z in zip(candidates, zones) if needs_verification(z, ctx.config)]
    detections = verify(to_verify) if to_verify else {}

    decisions = [decide(c, s, z, detections.get(c.track_id) if c.track_id in detections else None, ctx)
                 for c, s, z in zip(candidates, scores, zones)]
    sources = getattr(verify, "sources", {})                 # RoiVerifier: skąd był wynik YOLO
    for d in decisions:
        d.rules = ctx.classifier.fired_rules(d.candidate, ctx.frame_h)
        d.yolo_source = sources.get(d.candidate.track_id) if d.candidate.track_id in detections else None
    update_funnel(funnel, decisions, len(to_verify))
    return decisions


def update_funnel(funnel: Funnel, decisions: list[Decision], verified: int) -> None:
    """Zlicza, ile kandydatów odpadło na którym etapie."""
    funnel.add("1_kandydaci", len(decisions))
    for zone in Zone:
        funnel.add(f"2_strefa_{zone.value}", sum(d.zone == zone for d in decisions))
    funnel.add("3_weryfikacja_YOLO", verified)
    funnel.add("4_wygaszone_suppress", sum(d.reason == "suppress" for d in decisions))
    funnel.add("4_filtr_LED_PWM", sum(d.reason == "filtr LED/PWM" for d in decisions))
    funnel.add("5_alarm_z_pojazdem", sum(d.alarm and d.vehicle_detected for d in decisions))
    funnel.add("5_alarm_fallback", sum(d.alarm and not d.vehicle_detected for d in decisions))
