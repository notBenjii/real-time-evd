"""Weryfikator VLM: mały model wizja-język ogląda wycinek pojazdu po NOWYM alarmie i może go wycofać.

Zasady (pkt 13.5 specyfikacji):
- NIGDY nie blokuje pierwszego alarmu: pytanie idzie do osobnego wątku, pipeline nie czeka
  (TTAL bez zmian). Brak odpowiedzi (model się wczytuje, kolejka pełna, błąd) = alarm zostaje.
- Może alarm najwyżej WYCOFAĆ: odpowiedź „nie” -> pojazd znika z wyniku, dopóki kolejne
  sprawdzenie (co `recheck_s` sekund filmu) nie powie „tak”. Sam nigdy nie włącza alarmu.
- Model wczytywany w tle (z cache kompilacji) – start pipeline'u nie czeka.

Pojazdy rozpoznajemy po `EmergencyVehicle.track_id` (stały numer z src/fusion/box_smoother.py).
Backend (OpenVINO GenAI VLMPipeline) jest wymienny – testy podstawiają atrapę.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from src.config import resolve_path
from src.types import Box, EmergencyVehicle

log = logging.getLogger(__name__)


class VlmBackend(Protocol):
    def ask(self, image_rgb: np.ndarray) -> str:
        """Odpowiedź modelu (tekst) na pytanie z configu o obraz RGB uint8 HxWx3."""


class GenAIBackend:
    """OpenVINO GenAI VLMPipeline (import tylko tutaj – bez pakietu weryfikator się wyłącza)."""

    def __init__(self, params: dict[str, Any]) -> None:
        import openvino as ov
        import openvino_genai as genai

        self.ov, self.prompt = ov, params["prompt"]
        cache = resolve_path(params["cache_dir"]) if params.get("cache_dir") else None
        kwargs = {"CACHE_DIR": str(cache)} if cache else {}
        self.pipe = genai.VLMPipeline(str(resolve_path(params["model_dir"])), params["device"], **kwargs)
        self.config = genai.GenerationConfig()
        self.config.max_new_tokens, self.config.do_sample = params["max_new_tokens"], False

    def ask(self, image_rgb: np.ndarray) -> str:
        image = self.ov.Tensor(np.ascontiguousarray(image_rgb)[None])
        return str(self.pipe.generate(self.prompt, image=image, generation_config=self.config)).strip()


def parse_verdict(text: str) -> bool | None:
    """„yes…” / „tak…” -> True, „no…” / „nie…” -> False, inne -> None (nie wiadomo = alarm zostaje)."""
    word = text.strip().lower().lstrip("'\"").split(maxsplit=1)[0].strip(".,!'\"") if text.strip() else ""
    return True if word in ("yes", "tak") else False if word in ("no", "nie") else None


@dataclass
class VehicleCheck:
    """Stan weryfikacji jednego pojazdu (jednego epizodu alarmu)."""

    verdict: bool | None = None     # None = jeszcze nie wiadomo
    asked_at_s: float | None = None # czas filmu ostatniego pytania
    pending: bool = False
    answer: str = ""


def crop_vehicle(frame: np.ndarray, box: Box, margin: float, size: int) -> np.ndarray:
    """Wycinek pojazdu z marginesem, kwadrat `size` px, RGB (kopia – klatka należy do części A)."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box.expand(margin, margin, margin, margin).clip(w, h).to_int()
    crop = frame[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


class VlmVerifier:
    """Asynchroniczna weryfikacja alarmów; update() wołany co klatkę po wygładzaniu ramek."""

    def __init__(self, params: dict[str, Any],
                 backend_factory: Callable[[dict[str, Any]], VlmBackend] | None = None) -> None:
        self.params, self.enabled = params, params["enabled"]
        self.checks: dict[int, VehicleCheck] = {}
        self.queue: queue.Queue = queue.Queue(maxsize=params["queue_size"])
        self.backend: VlmBackend | None = None
        self.stats_data = {"queries": 0, "answers": 0, "retracted_frames": 0, "latency_s": 0.0,
                           "load_s": None, "error": None}
        if self.enabled:
            factory = backend_factory or GenAIBackend
            threading.Thread(target=self._worker, args=(factory,), name="vlm-verifier", daemon=True).start()
            if params.get("wait_for_load_s"):
                self.wait_idle(params["wait_for_load_s"])   # start przed filmem, nie w trakcie

    def update(self, frame: np.ndarray, timestamp_s: float,
               vehicles: list[EmergencyVehicle]) -> tuple[list[EmergencyVehicle], list[EmergencyVehicle]]:
        """(pojazdy z alarmem, wycofane przez VLM). Pojazd bez alarmu w tej klatce = koniec epizodu."""
        if not self.enabled:
            return vehicles, []
        ids = {v.track_id for v in vehicles}
        self.checks = {tid: c for tid, c in self.checks.items() if tid in ids}
        kept, retracted = [], []
        for v in vehicles:
            check = self.checks.setdefault(v.track_id, VehicleCheck())
            self._maybe_ask(check, frame, v, timestamp_s)
            (retracted if check.verdict is False else kept).append(replace(v, vlm_verdict=check.verdict))
        self.stats_data["retracted_frames"] += int(bool(retracted) and not kept)
        return kept, retracted

    def _maybe_ask(self, check: VehicleCheck, frame: np.ndarray, v: EmergencyVehicle, t: float) -> None:
        """Pytanie dla nowego pojazdu albo po `recheck_s`; pełna kolejka = spróbujemy w kolejnej klatce."""
        due = check.asked_at_s is None or t - check.asked_at_s >= self.params["recheck_s"]
        if check.pending or not due:
            return
        image = crop_vehicle(frame, v.box, self.params["crop_margin"], self.params["image_size"])
        try:
            self.queue.put_nowait((check, image))
        except queue.Full:
            return
        check.pending, check.asked_at_s = True, t
        self.stats_data["queries"] += 1

    def _worker(self, factory: Callable[[dict[str, Any]], VlmBackend]) -> None:
        """Wątek: wczytanie modelu, potem odpowiedzi na pytania z kolejki."""
        start = time.perf_counter()
        try:
            self.backend = factory(self.params)
        except Exception as exc:  # noqa: BLE001 – brak pakietu/modelu: weryfikator milknie, pipeline działa
            self.stats_data["error"] = f"{type(exc).__name__}: {exc}"
            log.warning("Weryfikator VLM wyłączony: %s", self.stats_data["error"])
            return
        self.stats_data["load_s"] = round(time.perf_counter() - start, 2)
        log.info("Weryfikator VLM gotowy (%s, %.1f s)", self.params["device"], self.stats_data["load_s"])
        while True:
            check, image = self.queue.get()
            self._answer(check, image)
            self.queue.task_done()

    def _answer(self, check: VehicleCheck, image: np.ndarray) -> None:
        start = time.perf_counter()
        try:
            check.answer = self.backend.ask(image)
        except Exception as exc:  # noqa: BLE001 – jedna nieudana odpowiedź nie zatrzymuje wątku
            check.answer = f"błąd: {exc}"
        self.stats_data["latency_s"] += time.perf_counter() - start
        self.stats_data["answers"] += 1
        verdict = parse_verdict(check.answer)
        check.verdict = verdict if verdict is not None else check.verdict
        check.pending = False

    def wait_idle(self, timeout_s: float = 30.0) -> None:
        """Czeka, aż model się wczyta i odpowie na wszystkie pytania (testy, raporty)."""
        deadline = time.perf_counter() + timeout_s
        while (self.backend is None and self.stats_data["error"] is None) or self.queue.unfinished_tasks:
            if time.perf_counter() > deadline:
                return
            time.sleep(0.01)

    def stats(self) -> dict[str, Any]:
        s = dict(self.stats_data)
        answers = s.pop("latency_s")
        s["mean_latency_ms"] = round(1000 * answers / s["answers"], 1) if s["answers"] else None
        s["enabled"], s["device"] = self.enabled, self.params["device"]
        return s
