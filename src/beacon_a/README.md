# Część A – detektor migających świateł

Tu (i tylko tu) rozwijacie swój kod. Wystarczy jedna klasa:

```python
# src/beacon_a/flicker.py
from src.interface.beacon_source import BeaconCandidate, BeaconFeatures, BeaconSource, Box


class FlickerBeaconSource(BeaconSource):
    def __init__(self, config):
        super().__init__(config)
        self.params = config.get("beacon_a", {})   # własna sekcja w config.yaml

    def reset(self):
        ...                                         # wyczyść historię przed nowym filmem

    def get_candidates(self, frame, frame_id, timestamp_s):
        # frame: obraz BGR uint8 (OpenCV), NIE modyfikuj go w miejscu
        return [
            BeaconCandidate(
                frame_id=frame_id,
                box=Box(100, 50, 140, 62),          # piksele [x_min, y_min, x_max, y_max]
                score=0.9,                          # 0 = na pewno nie kogut, 1 = na pewno kogut
                track_id=None,                      # None -> nada go nasz tracker
                features=BeaconFeatures(            # każda cecha może być None
                    flicker_score=0.8, frequency_hz=3.5, color="blue",
                    brightness=0.95, blob_area=480, duration_s=0.4,
                ),
            )
        ]
```

Podpięcie – jedna linia w `config.yaml`:

```yaml
beacon:
  source: "src.beacon_a.flicker:FlickerBeaconSource"
```

Szybki test: `python -m pytest -q` oraz `python -m src.pipeline.run_video videos/synthetic.mp4`.
