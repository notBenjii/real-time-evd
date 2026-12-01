"""Wspólne typy danych całego projektu.

Wszystkie ramki to `Box` w pikselach [x_min, y_min, x_max, y_max].
Uruchom `python -m src.types`, żeby zobaczyć przykład.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any


# ---------------------------------------------------------------------------
# Box
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    """Prostokąt w pikselach. Niezmienny, więc bezpiecznie można go przekazywać dalej."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @classmethod
    def from_list(cls, values: list[float] | tuple[float, ...]) -> Box:
        """Tworzy ramkę z [x_min, y_min, x_max, y_max]."""
        x_min, y_min, x_max, y_max = (float(v) for v in values)
        return cls(x_min, y_min, x_max, y_max)

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> Box:
        """Tworzy ramkę z lewego górnego rogu i rozmiaru (format OpenCV)."""
        return cls(float(x), float(y), float(x + w), float(y + h))

    @classmethod
    def from_center(cls, cx: float, cy: float, w: float, h: float) -> Box:
        """Tworzy ramkę ze środka i rozmiaru (format wyjścia YOLO)."""
        return cls(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def intersection(self, other: Box) -> float:
        """Pole części wspólnej dwóch ramek."""
        w = min(self.x_max, other.x_max) - max(self.x_min, other.x_min)
        h = min(self.y_max, other.y_max) - max(self.y_min, other.y_min)
        return max(0.0, w) * max(0.0, h)

    def iou(self, other: Box) -> float:
        """Intersection over Union: 0 = rozłączne, 1 = identyczne."""
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def union(self, other: Box) -> Box:
        """Najmniejsza ramka obejmująca obie (np. kilka plam jednego koguta)."""
        return Box(min(self.x_min, other.x_min), min(self.y_min, other.y_min),
                   max(self.x_max, other.x_max), max(self.y_max, other.y_max))

    def expand(self, left: float = 0.0, right: float = 0.0,
               up: float = 0.0, down: float = 0.0) -> Box:
        """Powiększa ramkę o wielokrotności własnej szerokości (left/right) i wysokości (up/down)."""
        w, h = self.width, self.height
        return Box(self.x_min - left * w, self.y_min - up * h,
                   self.x_max + right * w, self.y_max + down * h)

    def clip(self, frame_w: int, frame_h: int) -> Box:
        """Przycina ramkę do granic klatki."""
        return Box(min(max(self.x_min, 0.0), frame_w), min(max(self.y_min, 0.0), frame_h),
                   min(max(self.x_max, 0.0), frame_w), min(max(self.y_max, 0.0), frame_h))

    def shift(self, dx: float, dy: float) -> Box:
        """Przesuwa ramkę – np. z układu wycinka do układu pełnej klatki."""
        return Box(self.x_min + dx, self.y_min + dy, self.x_max + dx, self.y_max + dy)

    def scale(self, sx: float, sy: float) -> Box:
        """Przeskalowanie – np. z klatki roboczej (1080p) do oryginału (4K)."""
        return Box(self.x_min * sx, self.y_min * sy, self.x_max * sx, self.y_max * sy)

    def to_int(self) -> tuple[int, int, int, int]:
        """Współrzędne całkowite do rysowania i wycinania (numpy/OpenCV)."""
        return int(self.x_min), int(self.y_min), int(math.ceil(self.x_max)), int(math.ceil(self.y_max))

    def to_list(self, ndigits: int = 1) -> list[float]:
        """Lista do JSON-a: [x_min, y_min, x_max, y_max]."""
        return [round(float(self.x_min), ndigits), round(float(self.y_min), ndigits),
                round(float(self.x_max), ndigits), round(float(self.y_max), ndigits)]


# ---------------------------------------------------------------------------
# Wyniki detektora
# ---------------------------------------------------------------------------
@dataclass
class VehicleDetection:
    """Jedna ramka z naszego YOLO. `class_name` pochodzi z config.yaml, nie z numeru."""

    box: Box
    class_name: str
    confidence: float
    track_id: int | None = None


# ---------------------------------------------------------------------------
# Kandydat z części A
# ---------------------------------------------------------------------------
COLORS = ("red", "blue", "amber", "white", "other")


@dataclass
class BeaconFeatures:
    """Cechy migającej plamy. Każda może być None – kod musi to obsłużyć."""

    flicker_score: float | None = None   # 0–1, jak bardzo miga
    frequency_hz: float | None = None    # częstotliwość migania
    color: str | None = None             # jedna z COLORS
    brightness: float | None = None      # 0–1
    blob_area: float | None = None       # pole plamy w pikselach
    duration_s: float | None = None      # jak długo plama już istnieje
    extra: dict[str, Any] = field(default_factory=dict)   # dowolne dodatkowe cechy części A
                                                           # (np. crest_factor, halo_saturation)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BeaconFeatures:
        """Tworzy cechy ze słownika. Brakujące = None, nieznane klucze trafiają do `extra`."""
        data = dict(data or {})
        known = {f.name for f in fields(cls)} - {"extra"}
        extra = {**data.pop("extra", {}), **{k: v for k, v in data.items() if k not in known}}
        return cls(**{k: v for k, v in data.items() if k in known}, extra=extra)

    def get(self, name: str) -> Any:
        """Cecha po nazwie – standardowa albo z `extra`; None, gdy jej nie ma."""
        if name != "extra" and hasattr(self, name):
            return getattr(self, name)
        return self.extra.get(name)

    def to_dict(self) -> dict[str, Any]:
        """Płaski słownik: cechy standardowe + extra (do CSV i klasyfikatora)."""
        flat = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"}
        return {**flat, **self.extra}


@dataclass
class BeaconCandidate:
    """Jedna migająca plama zgłoszona przez część A (BeaconSource)."""

    frame_id: int
    box: Box
    score: float                         # 0 = na pewno nie kogut, 1 = na pewno kogut
    track_id: int | None = None          # None -> nada go nasz tracker
    features: BeaconFeatures = field(default_factory=BeaconFeatures)

    def __post_init__(self) -> None:
        # Część A może podać zwykły dict – zamieniamy go na BeaconFeatures.
        if isinstance(self.features, dict) or self.features is None:
            self.features = BeaconFeatures.from_dict(self.features)


# ---------------------------------------------------------------------------
# Wynik dla klatki (format JSONL z regulaminu)
# ---------------------------------------------------------------------------
@dataclass
class EmergencyVehicle:
    """Pojazd z aktywnym kogutem w danej klatce."""

    confidence: float
    box: Box
    lightbar_box: Box | None = None
    track_id: int | None = None          # tylko do rysowania, nie trafia do JSON
    detected: bool = True                # False = ramka szacowana z koguta (fallback); nie trafia do JSON
    vlm_verdict: bool | None = None      # weryfikator VLM: True / False / None (nie pytany); nie trafia do JSON

    def to_dict(self, scale: tuple[float, float] = (1.0, 1.0)) -> dict[str, Any]:
        """Słownik do JSONL; `scale` przelicza ramki z klatki roboczej na piksele oryginału."""
        result: dict[str, Any] = {
            "confidence": round(float(self.confidence), 4),
            "box_2d": self.box.scale(*scale).to_list(),
        }
        if self.lightbar_box is not None:
            result["lightbar_box_2d"] = self.lightbar_box.scale(*scale).to_list()
        return result


@dataclass
class FrameResult:
    """Odpowiedź pipeline'u dla jednej klatki."""

    frame_id: int
    timestamp_s: float
    vehicles: list[EmergencyVehicle] = field(default_factory=list)
    # Klatka robocza -> oryginał (np. (2.0, 2.0) dla 4K przetwarzanego w 1080p). Ramki w `vehicles`
    # są w pikselach klatki roboczej; to_dict() zwraca je w pikselach ORYGINAŁU.
    scale: tuple[float, float] = (1.0, 1.0)
    # Tylko do rysowania i statystyk – NIE trafia do JSON (decyzje kaskady, ramki YOLO).
    debug: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def emergency_active(self) -> bool:
        return len(self.vehicles) > 0

    def to_dict(self) -> dict[str, Any]:
        """Słownik dokładnie w formacie z regulaminu."""
        return {
            "frame_id": self.frame_id,
            "timestamp_s": round(self.timestamp_s, 4),
            "emergency_active": self.emergency_active,
            "vehicles": [v.to_dict(self.scale) for v in self.vehicles],
        }


if __name__ == "__main__":
    import json

    a = Box(10, 10, 50, 30)
    b = Box.from_xywh(30, 20, 40, 40)
    print("IoU:", round(a.iou(b), 3), "suma:", a.union(b).to_list())
    cand = BeaconCandidate(0, a, 0.9, features={"color": "blue"})
    print("cechy:", cand.features)
    result = FrameResult(0, 0.0, [EmergencyVehicle(0.87, b, a)])
    print(json.dumps(result.to_dict()))
