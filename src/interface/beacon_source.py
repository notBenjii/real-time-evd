"""Interfejs z częścią A – JEDYNE miejsce styku.

Część A tworzy klasę dziedziczącą po `BeaconSource` i wpisuje ją w config.yaml:

    beacon:
      source: "src.beacon_a.moj_modul:MojaKlasa"

Reszta pipeline'u nie wymaga żadnych zmian.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.pipeline.static_mask import StaticMask
from src.types import BeaconCandidate, BeaconFeatures, Box  # noqa: F401  (re-eksport dla części A)


class BeaconSource(ABC):
    """Źródło kandydatów na migające koguty.

    Wywoływane dla KAŻDEJ klatki, po kolei. Może trzymać stan między klatkami
    (np. historię jasności do liczenia częstotliwości migania).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """`config` to cały config.yaml – można dodać własną sekcję, np. `beacon_a:`."""
        self.config = config
        self.fps: float | None = None
        self.static_mask: StaticMask | None = None
        # Górne części pojazdów z detekcji pełnoklatkowej (ścieżka „pojazd najpierw”), piksele
        # klatki roboczej. Tam MOŻNA użyć czulszych progów; ignorowanie = kod działa tak samo.
        self.focus_rois: list[Box] = []

    def configure(self, fps: float, static_mask: StaticMask | None) -> None:
        """Wołane przed filmem: FPS i maska statyczna (OSD, maska auta).

        `static_mask.array` (uint8, 255 = pomijaj) jest aktualizowana w trakcie filmu –
        czytaj ją przy każdej klatce. Nadpisz, jeśli potrzebujesz więcej przygotowań.
        """
        self.fps, self.static_mask = fps, static_mask

    def set_focus_rois(self, rois: list[Box]) -> None:
        """Wołane przed get_candidates(): obszary, gdzie pojazd jest pewny (patrz self.focus_rois)."""
        self.focus_rois = list(rois)

    @abstractmethod
    def get_candidates(self, frame: np.ndarray, frame_id: int,
                       timestamp_s: float) -> list[BeaconCandidate]:
        """Zwraca migające plamy w klatce (BGR, uint8). Pusta lista = nic nie miga."""

    def reset(self) -> None:
        """Czyści stan przed nowym filmem. Nadpisz, jeśli klasa trzyma historię."""


def create_beacon_source(config: dict[str, Any]) -> BeaconSource:
    """Tworzy implementację wskazaną w `beacon.source` ("moduł:Klasa")."""
    spec = config["beacon"]["source"]
    module_name, _, class_name = spec.partition(":")
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"Nie mogę załadować beacon.source='{spec}' z config.yaml: {exc}") from exc
    if not issubclass(cls, BeaconSource):
        raise TypeError(f"{spec} musi dziedziczyć po BeaconSource")
    return cls(config)
