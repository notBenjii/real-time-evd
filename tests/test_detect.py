# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Testy automatyczne: małe programy, które same sprawdzają, czy kod robi to, co
# powinien. Każda funkcja zaczynająca się od „test_” to jeden test.
# „assert X” znaczy: „X MUSI być prawdą – jeśli nie, test kończy się błędem”.
#
# Uruchomienie (z głównego folderu):  python -m pytest -q
# Wynik „6 passed” = wszystko działa. Testy nie potrzebują modelu YOLO.
# Sprawdzają: src/lights.py, src/detect.py, src/vehicles.py.
# =============================================================================

import json

import cv2
import numpy as np

from scripts.make_synthetic_video import BEACON_LEFT, BLINKER, draw_frame, make_synthetic_video
from src.config import load_config
from src.detect import AlarmChecker, process_video
from src.lights import Light, LightDetector, blink_frequency
from src.vehicles import decode

CONFIG = load_config()                   # prawdziwe ustawienia z config.yaml
FPS = 30.0                               # testowe filmy mają 30 klatek na sekundę


# Pomocnik: przepuszcza klatki przez wykrywacz świateł i zbiera pewne światła
# razem z czasem, w którym je znaleziono.
def lights_over_time(frames):
    detector = LightDetector(CONFIG["lights"], FPS)
    found = []
    for i, frame in enumerate(frames):
        found += [(i / FPS, light) for light in detector.update(frame) if light.score >= CONFIG["lights"]["min_score"]]
    return found


# Kogut na dachu sztucznego pojazdu ma zostać znaleziony (dopiero gdy zaczyna migać, od 2. sekundy),
# a kierunkowskaz (1.5 mignięcia/s, za wolno jak na koguta) – zignorowany.
def test_beacon_on_roof_is_found_and_blinker_ignored():
    found = lights_over_time(draw_frame(i / FPS, 2.0, 5.0) for i in range(150))
    roof = [light for _, light in found if light.box[3] <= BEACON_LEFT[3] + 10]
    assert roof and min(t for t, _ in found) >= 2.0
    assert not [light for _, light in found if light.box[1] >= BLINKER[1] - 10]
    assert all(2.0 <= light.hz <= 8.0 for light in roof)


# Światło, które świeci cały czas (np. STOP), nie może być uznane za koguta.
def test_steady_light_is_ignored():
    frame = np.full((360, 640, 3), 50, np.uint8)
    cv2.circle(frame, (320, 140), 16, (0, 0, 230), -1)   # czerwona poświata
    cv2.circle(frame, (320, 140), 6, (255, 255, 255), -1)  # biały rdzeń
    assert lights_over_time([frame] * 60) == []          # 60 identycznych klatek → brak świateł


# Sygnał: 5 klatek „zapalone”, 5 „zgaszone”, przy 30 klatkach/s → 3 mignięcia na sekundę.
def test_blink_frequency():
    signal = (np.arange(30) % 10 < 5).astype(np.float32)
    assert abs(blink_frequency(signal, FPS) - 3.0) < 0.3


# Cały film od początku do końca, bez modelu YOLO: pliki wyników powstają,
# alarm zaczyna się niedługo po pierwszym błysku i gaśnie po końcu migania.
# tmp_path = folder tymczasowy, który pytest sam tworzy i sprząta.
def test_whole_video_without_model(tmp_path):
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=6, fps=FPS, beacon_start_s=2, beacon_end_s=5)
    config = {**CONFIG, "output": {"dir": str(tmp_path / "out")},
              "vehicles": {**CONFIG["vehicles"], "model_xml": "brak.xml"}}   # celowo nieistniejący model
    run_dir = process_video(video, config)
    rows = [json.loads(line) for line in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    active = [r["timestamp_s"] for r in rows if r["emergency_active"]]
    assert len(rows) == 180 and (run_dir / "annotated.mp4").stat().st_size > 0
    assert 2.0 <= active[0] <= 2.8 and active[-1] <= 5.0 + CONFIG["alarm"]["hold_s"] + 0.1
    assert set(rows[0]) == {"frame_id", "timestamp_s", "emergency_active", "vehicles"}


# Odczyt wyniku YOLO: z dwóch nakładających się ramek „samochodu” zostaje jedna (ta pewniejsza),
# a ramka innej klasy (klasa 0 = osoba) jest pomijana.
def test_decode_keeps_wanted_classes_after_nms():
    output = np.zeros((84, 3), np.float32)               # 4 wiersze ramki + 80 klas, 3 propozycje
    output[:4] = [[100, 102, 300], [100, 101, 300], [40, 40, 40], [40, 40, 40]]
    output[4 + 2] = [0.9, 0.8, 0.0]                      # klasa 2 = samochód
    output[4 + 0, 2] = 0.95                              # trzecia propozycja to osoba
    result = decode(output, 0.25, 0.45, [2, 5, 7])
    assert len(result) == 1 and result[0][1] == 2 and abs(result[0][2] - 0.9) < 1e-6


# Alarm wymaga pojazdu POD światłem; dwa światła na jednym aucie = jeden pojazd (z wyższą pewnością),
# a światło bez pojazdu pod spodem nie daje alarmu. FakeDetector udaje model YOLO.
def test_alarm_needs_vehicle_under_light_and_counts_it_once():
    class FakeDetector:
        def detect(self, frame):
            return [((100, 100, 300, 250), "car", 0.8), ((500, 100, 600, 200), "truck", 0.9)]

    checker = AlarmChecker(CONFIG, FakeDetector())
    lights = [Light(1, "blue", (150, 90, 160, 98), 4.0, 0.9), Light(2, "red", (200, 90, 210, 98), 4.0, 0.5),
              Light(3, "red", (800, 90, 810, 98), 4.0, 0.9)]
    vehicles = checker.update(lights, None, 0.0)
    assert vehicles == [((100, 100, 300, 250), 0.72)]   # 0.9 (światło) × 0.8 (YOLO)
