# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# To jest „dyrygent” całego programu. Bierze film i dla KAŻDEJ klatki po kolei:
#   1. prosi src/lights.py o listę migających świateł,
#   2. sprawdza przez src/vehicles.py (model YOLO), czy pod światłem stoi pojazd,
#   3. decyduje: ALARM (pojazd uprzywilejowany) albo brak alarmu,
#   4. rysuje wynik na klatce i dopisuje ją do nowego filmu (annotated.mp4),
#   5. zapisuje wynik klatki do pliku frames.jsonl.
# Na końcu zapisuje podsumowanie (stats.json).
#
# Kto z niego korzysta: aplikacja w przeglądarce (app/streamlit_app.py) woła process_video().
# Można go też uruchomić bez przeglądarki:  python -m src.detect videos/film.mp4
# Wszystkie wyniki trafiają do folderu outputs/<nazwa_filmu>_<data-godzina>/.
# =============================================================================

import json                              # zapis danych w formacie tekstowym JSON
import time                              # mierzenie czasu (do liczenia szybkości – FPS)
from datetime import datetime            # aktualna data i godzina (do nazwy folderu wyników)
from pathlib import Path                 # wygodna praca ze ścieżkami do plików

import cv2                               # OpenCV – tu używamy go do rysowania prostokątów i napisów

from src.config import load_config, project_path
from src.lights import LightDetector
from src.vehicles import VehicleDetector, model_exists
from src.video import VideoWriter, count_frames, read_frames

# Kolory rysowania w formacie BGR (niebieski, zielony, czerwony) – tak zapisuje kolory OpenCV.
LIGHT_COLORS = {"blue": (255, 140, 0), "red": (40, 40, 255), "amber": (0, 170, 255)}
ALARM_COLOR = (0, 0, 255)                # czerwony


# GŁÓWNA FUNKCJA: przetwarza cały film.
# Wejście: ścieżka do filmu, ustawienia (config), opcjonalnie gotowy model YOLO (detector)
#          i opcjonalnie funkcja on_frame, którą wołamy po każdej klatce (np. pasek postępu w przeglądarce).
# Wyjście: ścieżka do folderu z wynikami.
def process_video(video_path, config, detector=None, on_frame=None):
    video_path = Path(video_path)
    # Folder wyników, np. outputs/karetka_20261201-153000 (nazwa filmu + data i godzina).
    out_dir = project_path(config["output"]["dir"]) / f"{video_path.stem}_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)             # utwórz folder (i brakujące nadrzędne)
    # Jeśli nikt nie podał modelu, a plik modelu istnieje – wczytujemy go sami.
    if detector is None and model_exists(config["vehicles"]):
        detector = VehicleDetector(config["vehicles"])
    total = count_frames(video_path)                       # ile klatek ma film (do paska postępu)
    checker = AlarmChecker(config, detector)               # „sędzia” decydujący o alarmie
    lights, writer = None, None                            # utworzymy je przy pierwszej klatce
    frames, alarm_frames, first_alarm = 0, 0, None         # liczniki do podsumowania
    start = time.perf_counter()                            # stoper: start
    # „with open(…)” = otwórz plik do pisania i zamknij go automatycznie na końcu.
    with open(out_dir / "frames.jsonl", "w", encoding="utf-8") as jsonl:
        # Pętla „for” = powtórz dla każdej klatki filmu. read_frames oddaje po kolei:
        # numer klatki, jej czas w sekundach, obraz, FPS filmu i skalę (ile razy klatkę zmniejszono).
        for index, time_s, frame, fps, scale in read_frames(video_path, config["video"]["work_width"]):
            if lights is None:
                # Pierwsza klatka: teraz znamy FPS i rozmiar, więc tworzymy wykrywacz świateł i zapis filmu.
                lights = LightDetector(config["lights"], fps)
                writer = VideoWriter(out_dir / "annotated.mp4", fps, frame.shape[1], frame.shape[0])
            # Światła z tej klatki, ale tylko te z pewnością co najmniej min_score.
            found = [l for l in lights.update(frame) if l.score >= config["lights"]["min_score"]]
            # Pojazdy uprzywilejowane w tej klatce (pusta lista = brak alarmu).
            vehicles = checker.update(found, frame, time_s)
            frames += 1
            if vehicles:
                alarm_frames += 1
                first_alarm = time_s if first_alarm is None else first_alarm   # zapamiętaj pierwszy alarm
            # Jedna linia JSON na klatkę (format wymagany przez regulamin konkursu).
            jsonl.write(json.dumps(frame_record(index, time_s, vehicles, scale)) + "\n")
            # Rysujemy na KOPII klatki (frame.copy()), żeby nie psuć oryginału.
            picture = draw(frame.copy(), found, vehicles, frames / (time.perf_counter() - start))
            writer.write(picture)                          # dopisz klatkę do filmu wynikowego
            if on_frame:
                on_frame(index, total, picture)            # daj znać przeglądarce (postęp, podgląd)
    if writer:
        writer.close()                                     # domknij plik wideo
    seconds = time.perf_counter() - start                  # stoper: stop
    # Podsumowanie całego filmu – słownik (pary „nazwa: wartość”).
    stats = {"video": str(video_path), "frames": frames, "seconds": round(seconds, 2),
             "fps": round(frames / seconds, 1) if seconds else 0.0, "alarm_frames": alarm_frames,
             "first_alarm_s": first_alarm, "model": config["vehicles"]["model_xml"] if detector else None}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


# „Sędzia” alarmu: dostaje migające światła i decyduje, które z nich są na pojeździe.
class AlarmChecker:
    def __init__(self, config, detector):
        self.cfg = config["vehicles"]
        self.detector = detector                           # model YOLO albo None (gdy brak modelu)
        self.hold_s = config["alarm"]["hold_s"]            # jak długo trzymać alarm po ostatnim potwierdzeniu
        self.seen_vehicles, self.seen_at = [], None        # ostatnie pojazdy znalezione przez YOLO i kiedy
        self.last_vehicles, self.last_time = [], None      # ostatni alarm i kiedy był

    # Wejście: światła z tej klatki, sama klatka, czas w sekundach.
    # Wyjście: lista pojazdów uprzywilejowanych: [(prostokąt pojazdu, pewność), …].
    def update(self, lights, frame, time_s):
        # YOLO uruchamiamy tylko wtedy, gdy coś miga, i najwyżej co check_every_s sekund
        # (np. 2 razy na sekundę) – to oszczędza mnóstwo obliczeń.
        if lights and self.detector and (self.seen_at is None or time_s - self.seen_at >= self.cfg["check_every_s"]):
            self.seen_vehicles, self.seen_at = self.detector.detect(frame), time_s
        best = {}                                          # pojazd → najwyższa pewność (jeden pojazd liczymy raz)
        for light in lights:
            # Z modelem: szukamy pojazdu pod światłem. Bez modelu: zgadujemy prostokąt pod światłem.
            match = self._vehicle_under(light) if self.detector else box_below(light.box, self.cfg)
            if match is not None:
                box, confidence = match
                # Pewność końcowa = pewność światła × pewność YOLO, że to pojazd.
                best[box] = max(best.get(box, 0.0), round(light.score * confidence, 4))
        vehicles = list(best.items())
        if vehicles:
            self.last_vehicles, self.last_time = vehicles, time_s
        elif self.last_time is not None and time_s - self.last_time <= self.hold_s:
            # Kogut ma przerwy między błyskami – przez chwilę (hold_s) trzymamy ostatni alarm,
            # żeby nie migał on/off w rytm koguta.
            vehicles = self.last_vehicles
        return vehicles

    # Szuka wśród pojazdów z YOLO takiego, który stoi POD danym światłem.
    def _vehicle_under(self, light):
        light_x = (light.box[0] + light.box[2]) / 2        # środek światła w poziomie
        light_y = (light.box[1] + light.box[3]) / 2        # środek światła w pionie
        best = None
        for box, _, confidence in self.seen_vehicles:
            # Warunek „pod światłem”: światło jest nad pojazdem w poziomie (między lewą a prawą krawędzią)
            # i w górnej części pojazdu albo trochę nad nim (kogut na dachu).
            under_light = box[0] <= light_x <= box[2] and box[1] - (box[3] - box[1]) * 0.5 <= light_y <= (box[1] + box[3]) / 2
            if under_light and (best is None or confidence > best[1]):
                best = (box, confidence)                   # zostaw najpewniejszy
        return best


# Bez modelu YOLO: zgadujemy, gdzie jest pojazd – prostokąt pod światłem,
# kilka razy szerszy i wyższy niż samo światło (proporcje z config.yaml).
def box_below(light_box, cfg):
    x0, y0, x1, y1 = light_box
    w = x1 - x0
    guess = cfg["guess_without_model"]
    cx = (x0 + x1) / 2
    return (cx - guess["width"] * w / 2, y0, cx + guess["width"] * w / 2, y0 + guess["height"] * w), guess["confidence"]


# Wynik jednej klatki w formacie z regulaminu. Prostokąty mnożymy przez scale,
# żeby były w pikselach ORYGINALNEGO filmu (klatki mogły być zmniejszone).
def frame_record(index, time_s, vehicles, scale):
    return {"frame_id": index, "timestamp_s": round(time_s, 4), "emergency_active": bool(vehicles),
            "vehicles": [{"confidence": float(confidence), "box_2d": [round(float(v) * scale, 1) for v in box]}
                         for box, confidence in vehicles]}


# Rysuje na obrazie: ramki wokół świateł, czerwone ramki pojazdów, napis ALARM i szybkość (FPS).
def draw(picture, lights, vehicles, fps):
    for light in lights:
        x0, y0, x1, y1 = map(int, light.box)               # int = liczba całkowita (piksel)
        cv2.rectangle(picture, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), LIGHT_COLORS[light.color], 2)
    for (x0, y0, x1, y1), confidence in vehicles:
        cv2.rectangle(picture, (int(x0), int(y0)), (int(x1), int(y1)), ALARM_COLOR, 3)
        cv2.putText(picture, f"uprzywilejowany {confidence:.2f}", (int(x0), max(20, int(y0) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ALARM_COLOR, 2)
    if vehicles:
        cv2.putText(picture, "ALARM", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ALARM_COLOR, 4)
    cv2.putText(picture, f"FPS {fps:.1f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return picture


# Ten fragment działa tylko przy uruchomieniu z terminala:  python -m src.detect film.mp4
# (sys.argv[1] = pierwszy argument po nazwie programu, czyli ścieżka do filmu).
if __name__ == "__main__":
    import sys

    print(process_video(sys.argv[1], load_config()))
