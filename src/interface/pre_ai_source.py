"""Adapter części A (moduł Pre-AI z src/beacon_a) do naszego interfejsu BeaconSource.

Pre-AI ma własną pętlę (PreAISession), ale jego rdzeń – PreAIPipeline.process() – przetwarza
JEDNĄ klatkę. Wołamy go z naszej pętli dla KAŻDEJ klatki, więc:
- jedno dekodowanie (nasz VideoReader), klatka przez referencję, bez kopii i bez modyfikacji,
- każda klatka dostaje decyzję (JSONL z regulaminu), a nie tylko te powyżej progu Pre-AI.

Tory świateł Pre-AI (LightTrack) -> BeaconCandidate:
  box = bbox_norm x rozmiar klatki, score = track_prob, track_id = id toru Pre-AI,
  cechy: color, frequency_hz (hz), flicker_score (spectral_purity), brightness (halo_value/255),
  blob_area, duration_s; wszystkie pozostałe pola toru + frame_probability -> features.extra.

Kodu w src/beacon_a/ NIE zmieniamy. Ustawienia: config.yaml -> beacon_a (parametry Pre-AI w beacon_a.pre_ai,
profil w beacon_a.profile, nasze nadpisania w beacon_a.pre_ai_overrides).
focus_rois (ścieżka „pojazd najpierw”): na dachu pewnego pojazdu oddajemy tory od beacon_a.focus_track_prob,
także gdy pewność całej klatki jest poniżej min_frame_prob.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import fields
from typing import Any

import cv2
import numpy as np

from src.beacon_a.contracts import LightTrack
from src.beacon_a.pre_ai_config import active_profile, log_loaded_config
from src.beacon_a.pre_ai_pipeline import PipelineStats, PreAIConfig, PreAIPipeline
from src.interface.beacon_source import BeaconSource
from src.types import BeaconCandidate, BeaconFeatures, Box

log = logging.getLogger(__name__)
STANDARD_FROM_TRACK = {"track_id", "color", "cx_norm", "cy_norm", "w_norm", "h_norm", "hz", "spectral_purity",
                       "halo_value", "track_prob", "age_frames"}


class _ArrayFrame:
    """Udaje av.VideoFrame dla PreAIPipeline (używa tylko: reformat, to_ndarray, time)."""

    __slots__ = ("array", "time")

    def __init__(self, array: np.ndarray, time: float) -> None:
        self.array, self.time = array, time

    def to_ndarray(self, format: str = "bgr24") -> np.ndarray:  # noqa: A002 – nazwa jak w PyAV
        return self.array                                         # bez kopii; Pre-AI tylko czyta

    def reformat(self, width: int, height: int, format: str = "bgr24",  # noqa: A002
                 interpolation: str | None = None) -> _ArrayFrame:
        return _ArrayFrame(cv2.resize(self.array, (width, height), interpolation=cv2.INTER_AREA), self.time)


def pre_ai_config(config: dict[str, Any]) -> PreAIConfig:
    """PreAIConfig z config.yaml (beacon_a.pre_ai + profil) z naszymi nadpisaniami; próg pakietu = min_frame_prob."""
    params = config["beacon_a"]
    known = {f.name for f in fields(PreAIConfig)}
    overrides = params.get("pre_ai_overrides") or {}
    unknown = set(overrides) - known
    if unknown:
        raise KeyError(f"beacon_a.pre_ai_overrides: nieznane pola PreAIConfig {sorted(unknown)}")
    tuples = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
              for k, v in overrides.items()}
    base = PreAIConfig.from_config(config)
    return dataclasses.replace(base, **{**tuples, "prob_threshold": params["min_frame_prob"]})


def track_to_candidate(track: LightTrack, frame_id: int, w: int, h: int, fps: float,
                       extra: dict[str, Any]) -> BeaconCandidate:
    """Jeden tor światła Pre-AI -> nasz kandydat (ramka w pikselach klatki roboczej)."""
    box = Box.from_center(track.cx_norm * w, track.cy_norm * h, track.w_norm * w, track.h_norm * h).clip(w, h)
    features = BeaconFeatures(
        # Czystość widma = 0 przy fft_hz = 0 znaczy „widmo jeszcze nieliczone” (za mało próbek),
        # a nie „światło nie miga” – wtedy brak cechy (inaczej reguła swiatlo_stopu tnie młody kogut).
        flicker_score=track.spectral_purity if track.fft_hz > 0 else None,
        frequency_hz=track.hz if track.hz > 0 else None,
        color=track.color, brightness=track.halo_value / 255.0, blob_area=box.area,
        duration_s=track.age_frames / fps if fps else None,
        extra={**{f.name: getattr(track, f.name) for f in fields(LightTrack)
                  if f.name not in STANDARD_FROM_TRACK}, **extra})
    return BeaconCandidate(frame_id, box, float(track.track_prob), track.track_id, features)


class PreAIBeaconSource(BeaconSource):
    """Część A (Pre-AI) jako BeaconSource – wpinana w config.yaml: beacon.source."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.params = config["beacon_a"]
        self.reset()

    def reset(self) -> None:
        self.pipeline: PreAIPipeline | None = None
        self.stats = PipelineStats()
        self.vehicle_first_active = False             # czy pętla podaje dachy pojazdów (set_focus_rois)
        self.pending: dict[int, tuple[float, int]] = {}  # poczekalnia: track_id -> (od kiedy, ostatnia klatka)

    def set_focus_rois(self, rois: list) -> None:
        """Pętla z ścieżką „pojazd najpierw” woła to co klatkę – dopiero wtedy działa roof_only."""
        super().set_focus_rois(rois)
        self.vehicle_first_active = True

    def _start(self, frame: np.ndarray) -> None:
        """Pre-AI potrzebuje rozmiaru klatki i FPS – tworzymy go przy pierwszej klatce."""
        h, w = frame.shape[:2]
        cfg = pre_ai_config(self.config)
        fps = self.fps or cfg.base_fps
        log_loaded_config(cfg, f"config.yaml (beacon_a, profil: {active_profile(self.config) or 'domyślny'})", fps)
        self.pipeline = PreAIPipeline(w, h, fps, cfg, self.stats)
        log.info("Pre-AI: klatka %dx%d -> robocza Pre-AI %dx%d, %.2f FPS, próg pakietu %.2f",
                 w, h, self.pipeline.proc_w, self.pipeline.proc_h, fps, self.params["min_frame_prob"])

    def get_candidates(self, frame: np.ndarray, frame_id: int, timestamp_s: float) -> list[BeaconCandidate]:
        if self.pipeline is None:
            self._start(frame)
        analysed = self.stats.stage2_frames
        packet = self.pipeline.process(_ArrayFrame(frame, timestamp_s), frame_id)
        h, w = frame.shape[:2]
        if packet is None:                            # brak błysku albo pewność klatki < min_frame_prob
            ran = self.stats.stage2_frames > analysed  # tracker pracował w tej klatce (bramka otwarta)
            focus = self._focus_candidates(frame_id, w, h) if ran and self.focus_rois else []
            mode = self.pipeline.scene.mode
            return self._confirm(self._roof_score(self._color_rules(focus, mode, w)), frame_id, timestamp_s, mode)
        extra = {"frame_probability": packet.frame_probability, "light_mode": packet.light_mode,
                 "active_event_id": packet.active_event_id}
        cands = self._roof_only([track_to_candidate(t, frame_id, w, h, self.pipeline.fps, extra)
                                 for t in packet.tracks if self._keep(t, self.params["min_track_prob"])],
                                packet.light_mode)
        return self._confirm(self._roof_score(self._color_rules(cands, packet.light_mode, w)), frame_id, timestamp_s,
                             packet.light_mode)

    def _roof_score(self, cands: list[BeaconCandidate]) -> list[BeaconCandidate]:
        """Światło, które przeszło filtry Pre-AI (>= min_flashes błysków, kolory, crest) i leży na dachu wykrytego
        pojazdu (focus_rois), dostaje co najmniej roof_min_score – strefę UNSURE, czyli weryfikację YOLO
        (pojazd + model kogutów), zamiast odrzucenia przez sam wynik migania. Koguty karetki z 5–12 błyskami
        miały track_prob 0.10–0.17 (strefa NO) i YOLO ich w ogóle nie widziało. Tylko kolory roof_score_colors:
        białe/pomarańczowe na „dachu” to często niebo między drzewami albo odblask, gdy model pojazdów
        widzi pojazd w drzewach/domach."""
        floor = self.params["roof_min_score"]
        if not self.focus_rois or floor <= 0:
            return cands
        return [dataclasses.replace(c, score=max(c.score, floor))
                if c.features.color in self.params["roof_score_colors"]
                and any(roi.contains_point(*c.box.center) for roi in self.focus_rois) else c for c in cands]

    def _confirm(self, cands: list[BeaconCandidate], frame_id: int, t: float,
                 light_mode: str = "night") -> list[BeaconCandidate]:
        """Poczekalnia przed kaskadą/YOLO: nowy tor czeka beacon_a.confirm_s i musi przez ten czas przechodzić
        wszystkie filtry Pre-AI (przerwa najwyżej confirm_gap_frames klatek). Tor, który w poczekalni zniknął
        albo odpadł (fałszywka po 1. mignięciu), wypada z kolejki, zanim YOLO go zobaczy.
        Tylko w trybach confirm_modes (noc): w dzień fałszywek po roof_only i min_flashes już nie ma,
        a poczekalnia kosztowała czułość (wóz strażacki 73% -> 57% klatek z alarmem)."""
        wait, gap = self.params["confirm_s"], self.params["confirm_gap_frames"]
        self.pending = {tid: v for tid, v in self.pending.items() if frame_id - v[1] <= gap}
        out = []
        for c in cands:
            since = self.pending.get(c.track_id, (t, frame_id))[0]
            self.pending[c.track_id] = (since, frame_id)
            if t - since >= wait or light_mode not in self.params["confirm_modes"]:
                out.append(c)
        return out

    def _color_rules(self, cands: list[BeaconCandidate], light_mode: str, w: int) -> list[BeaconCandidate]:
        """Reguły kolorów: pomarańczowy tylko jako bonus, czerwony w nocy tylko z wyraźnym rytmem.

        - amber: lawety, kierunkowskazy, latarnie sodowe; sam nie jest kogutem uprzywilejowanym –
          zostaje tylko przy niebieskim/czerwonym kandydacie w promieniu amber_near_frac x szerokość,
        - red w nocy: tylne lampy i STOP aut (LED PWM, zasłanianie) migają bez rytmu – wymagamy czystości
          widmowej >= night_red_min_purity albo wielobłysku / naprzemienności z inną lampą (wig-wag),
        - red zawsze: błysk koguta to impuls (crest_factor = szczyt/średnia >= red_min_crest), a tylna lampa
          świeci cały czas i tylko chwilami jest zasłaniana (crest ~1.1–1.5). Pomiar na wozie strażackim:
          koguty 2.0–4.2, tylne lampy aut 1.1–1.5.
        """
        p = self.params
        colored = [c for c in cands if c.features.color in ("blue", "red")]
        near = p["amber_near_frac"] * w
        kept = []
        for c in cands:
            f = c.features
            if f.color == "amber" and p["amber_needs_blue_red"] and not any(
                    abs(o.box.center[0] - c.box.center[0]) <= near and abs(o.box.center[1] - c.box.center[1]) <= near
                    for o in colored):
                continue
            rhythmic = (f.flicker_score or 0.0) >= p["night_red_min_purity"] or f.get("is_multi_flash") \
                or (f.get("wigwag_corr") or 0.0) < p["night_red_wigwag_r"]
            if f.color == "red" and light_mode == "night" and not rhythmic:
                continue
            if f.color == "red" and (f.get("crest_factor") or 0.0) < p["red_min_crest"]:
                continue
            kept.append(c)
        return kept

    def _roof_only(self, cands: list[BeaconCandidate], light_mode: str) -> list[BeaconCandidate]:
        """beacon_a.roof_only: tylko kandydaci na dachu pojazdu z detekcji pełnoklatkowej (focus_rois).

        Kogut zawsze jest na pojeździe – światła na niebie, drzewach, oknach i w dolnej części aut
        (tylne lampy) odpadają. Brak wykrytych pojazdów = brak kandydatów. Bez ścieżki „pojazd najpierw”
        (np. sam Pre-AI w testach, eval_part_a) filtr jest nieaktywny. Działa tylko w trybach roof_only_modes:
        w nocy YOLO często nie widzi auta, a kaskada celowo pozwala wtedy na alarm z samego koguta (fallback).
        """
        if not (self.params["roof_only"] and self.vehicle_first_active
                and light_mode in self.params["roof_only_modes"]):
            return cands
        return [c for c in cands if any(roi.contains_point(*c.box.center) for roi in self.focus_rois)]

    def _keep(self, track: LightTrack, min_prob: float) -> bool:
        """Próg pewności, bez odbić i tylko światła, które naprawdę migają: >= min_flashes błysków.
        Jedno-dwa mignięcia nie dają kontekstu (niebo między gałęziami, odblask, znak przy ruchu kamery),
        a z tak młodego toru wychodził UNSURE, który YOLO potwierdzało. FFT z 1–2 błysków też nie jest rytmem.
        Tor niewidziany dłużej niż max_missed_s ma nieaktualną pozycję (auto odjechało) – ramka zostałaby
        na drodze ZA autem, więc go nie oddajemy."""
        fps = self.pipeline.fps if self.pipeline else 30.0
        return (track.track_prob >= min_prob and not (self.params["skip_reflections"] and track.is_reflection)
                and track.flash_count >= self.params["min_flashes"]
                and track.missed_frames <= self.params["max_missed_s"] * fps)

    def _focus_candidates(self, frame_id: int, w: int, h: int) -> list[BeaconCandidate]:
        """Klatka poniżej min_frame_prob: tory leżące na dachu pewnego pojazdu (focus_rois)."""
        tracker = self.pipeline.tracker
        extra = {"frame_probability": tracker.p_emergency, "light_mode": self.pipeline.scene.mode,
                 "active_event_id": -1, "from_focus_roi": True}
        cands = [track_to_candidate(t, frame_id, w, h, self.pipeline.fps, extra)
                 for t in tracker.snapshot_tracks(self.params["focus_track_prob"])
                 if self._keep(t, self.params["focus_track_prob"])]
        return [c for c in cands if any(roi.contains_point(*c.box.center) for roi in self.focus_rois)]
