# Część A – detektor migających świateł

Główna ścieżka: część A prowadzi pętlę i woła `EmergencyVerifier.process()` – przykład
w README projektu („Jak wywołać nas z pętli części A”). Ta sama logika może też działać jako
`BeaconSource` (wtedy działa nasza pętla, frontend i testy):

```python
# src/beacon_a/flicker.py
from src.interface.beacon_source import BeaconCandidate, BeaconFeatures, BeaconSource, Box
from src.tracking.tracker import IoUTracker


class FlickerBeaconSource(BeaconSource):
    def __init__(self, config):
        super().__init__(config)
        self.params = config.get("beacon_a", {})   # własna sekcja w config.yaml

    def configure(self, fps, static_mask):
        super().configure(fps, static_mask)         # self.fps, self.static_mask
        # Miganie liczymy dla ŚLEDZONYCH plam (ruch kamery!), nie dla stałych pikseli:
        self.tracker = IoUTracker({"iou_threshold": 0.1, "center_dist_frac": 1.0, "max_age_s": 0.6}, fps)

    def reset(self):
        ...                                         # wyczyść historię przed nowym filmem

    def get_candidates(self, frame, frame_id, timestamp_s):
        # frame: obraz BGR uint8 (klatka ROBOCZA), NIE modyfikuj go w miejscu.
        # Pomijaj piksele maski statycznej (OSD z datą/prędkością, maska auta):
        #   self.static_mask.array  – uint8, 255 = nie analizuj (aktualizowana w trakcie filmu)
        blobs = ...                                 # jasne plamy, każda z polami .box i .track_id
        self.tracker.update(blobs, frame_id)        # nadaje blob.track_id
        # ... dla każdego toru: historia jasności -> zapalenia -> częstotliwość, regularność
        return [
            BeaconCandidate(
                frame_id=frame_id,
                box=Box(100, 50, 140, 62),          # piksele TEJ klatki [x_min, y_min, x_max, y_max]
                score=0.9,                          # 0 = na pewno nie kogut, 1 = na pewno kogut
                track_id=7,                         # id toru plamy (albo None – nada nasz tracker)
                features={                          # dict albo BeaconFeatures; brakujące = None
                    "flicker_score": 0.8, "frequency_hz": 3.5, "color": "blue",
                    "brightness": 0.95, "blob_area": 480, "duration_s": 0.4,
                    "crest_factor": 4.2,            # dodatkowe cechy -> features.extra
                },
            )
        ]
```

Podpięcie – jedna linia w `config.yaml`:

```yaml
beacon:
  source: "src.beacon_a.flicker:FlickerBeaconSource"
```

Gdy część A prowadzi własną pętlę: maska jest w `verifier.static_mask.array` (aktualizowana
w `process()`; kandydaci leżący w masce i tak są przez nas odrzucani).
Atrapa `src/interface/mock_beacon.py` robi to wszystko w uproszczeniu – można podejrzeć.

Szybki test: `python -m pytest -q` oraz `python -m src.pipeline.run_video videos/synthetic.mp4`.

## Pre-AI (`feat/pre-ai`) – deterministyczny detektor kogutów, zero ML

Moduł PyAV + OpenCV + NumPy: dekodowanie, bramka pikselowa, tracking plam Core+Halo z kompensacją
ruchu kamery, analiza migotania (półokresy + FFT/czystość widmowa, wielobłyski), belka dachowa /
wig-wag, tłumienie odbić, tryby dzień/zmierzch/noc. Oddaje w RAM `CandidatePacket`
(kwadratowy wycinek ≥ 640 px, mapa 9x16, tracki, `active_event_id`).

| Plik | Rola |
|------|------|
| `pre_ai_pipeline.py` | kaskada + publiczne API `PreAISession` |
| `contracts.py` | `CandidatePacket`, `LightTrack`, `RealtimePeakBuffer` |
| `run_standalone.py` | test samego Pre-AI: tabela zdarzeń, `--save-debug` (JPG z wizualizacją) |
| `INTEGRATION_GUIDE.py` | wzorcowe użycie `PreAISession` z detektorem |

```python
from src.beacon_a.pre_ai_pipeline import PreAISession
with PreAISession("videos/nagranie.mp4") as session:
    for packet in session:
        crop = packet.get_roi_crop()          # widok bez kopii, bbox wraca przez crop_xyxy_to_frame()
```

Domyślny próg `prob_threshold=0.8`. Moduł nie jest jeszcze wpięty jako `BeaconSource` ani nie woła
`EmergencyVerifier` — to następny krok.
