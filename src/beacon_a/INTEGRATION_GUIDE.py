"""
INTEGRATION_GUIDE.py — jak podpiąć moduł Pre-AI ze SWOJEGO folderu / repozytorium.

Pre-AI to czysty, deterministyczny moduł CV (PyAV + OpenCV + NumPy). Uruchamia własny
wątek, czyta wideo i oddaje w RAM obiekty `CandidatePacket` — bez plików, bez JSON-a.

──────────────────────────── MINIMUM (5 linijek) ────────────────────────────

    # w tym repo (z katalogu głównego):
    from src.beacon_a.pre_ai_pipeline import PreAISession
    # albo z innego folderu: sys.path.append(r".../src/beacon_a"); from pre_ai_pipeline import PreAISession
    with PreAISession("nagranie.mp4") as session:
        for packet in session:
            boxes = my_detector(packet.get_roi_crop())     # ← Wasz model

───────────────────────────── CO JEST W PAKIECIE ─────────────────────────────

    packet.get_roi_crop()          np.ndarray (S, S, 3) BGR — kwadrat ≥ 640 px, WIDOK bez kopii
                                   (jeśli Wasz model modyfikuje wejście in-place → .copy())
    packet.crop_xyxy_to_frame(x1, y1, x2, y2)
                                   bbox z wycinka → bbox w pełnym kadrze (int, przycięty)
    packet.frame_bgr               pełna natywna klatka BGR (H, W, 3) uint8
    packet.roi_px                  (x1, y1, x2, y2) wycinka w px pełnego kadru
    packet.recommended_roi_norm    to samo znormalizowane do [0, 1]
    packet.frame_probability       0..1 — pewność Pre-AI dla tej klatki
    packet.emergency_score / packet.amber_score
    packet.active_event_id         ciągłe zdarzenie (te same światła → ten sam id)
    packet.spatial_prob_grid       np.ndarray (9, 16) float32 — mapa uwagi na kadrze
    packet.tracks                  tuple[LightTrack] — kolor, hz, spectral_purity, spectral_snr,
                                   is_paired_lightbar, is_reflection, track_prob, bbox_norm, …
    packet.frame_idx / packet.pts_sec / packet.timestamp_ms
    packet.light_mode              "night" | "dusk" | "day";  packet.mean_luma
    packet.ego_dx / packet.ego_dy  ruch kamery między klatkami (px roboczych)

──────────────────────────────── ZACHOWANIE ──────────────────────────────────

* Bufor ma 3 miejsca i NIGDY nie blokuje Pre-AI: jeśli model jest wolniejszy, stare pakiety
  są nadpisywane, a `get_next_packet()` zwraca najlepszy (najjaśniejszy błysk) spośród świeżych.
  Dzięki temu opóźnienie nie narasta.
* Pętla `for packet in session` kończy się po końcu wideo; błąd dekodowania → RuntimeError.
* Ręczny odbiór: `session.get_next_packet(timeout=0.5)` → CandidatePacket | None
  (None = timeout albo koniec; koniec sprawdzisz przez `session.finished`).
* Strojenie: `PreAIConfig(prob_threshold=0.6, ...)` — patrz pola w pre_ai_pipeline.py.

Uruchom ten plik, żeby zobaczyć przykład (detektor jest tu atrapą):
    python -m src.beacon_a.INTEGRATION_GUIDE videos/nagranie.mp4
"""
from __future__ import annotations

import os
import sys

try:  # python -m src.beacon_a.INTEGRATION_GUIDE
    from .pre_ai_pipeline import PreAIConfig, PreAISession
except ImportError:  # python INTEGRATION_GUIDE.py (z folderu src/beacon_a)
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pre_ai_pipeline import PreAIConfig, PreAISession  # type: ignore[no-redef]  # noqa: E402


def my_detector(crop):
    """ATRAPA — tu wstawcie wywołanie swojego modelu. Zwraca listę (x1, y1, x2, y2, conf)
    we współrzędnych WYCINKA."""
    h, w = crop.shape[:2]
    return [(0.3 * w, 0.2 * h, 0.7 * w, 0.8 * h, 0.5)]


def main(video_path: str) -> None:
    config = PreAIConfig(prob_threshold=0.80)
    with PreAISession(video_path, config) as session:
        for packet in session:
            crop = packet.get_roi_crop()                         # zero-copy view
            for x1, y1, x2, y2, conf in my_detector(crop):
                box_full = packet.crop_xyxy_to_frame(x1, y1, x2, y2)
                # przykładowa decyzja zespołu — łączenie z pewnością Pre-AI zależy od Was
                print(f"event={packet.active_event_id} frame={packet.frame_idx} "
                      f"pre_ai={packet.frame_probability:.2f} det={conf:.2f} bbox={box_full}")
        print("bufor:", session.buffer_stats)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("użycie: python INTEGRATION_GUIDE.py nagranie.mp4")
    main(sys.argv[1])
