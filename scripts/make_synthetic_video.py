# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Robi sztuczny film testowy: szary „pojazd” z migającym kogutem (niebieski i
# czerwony na zmianę, 4 razy na sekundę) oraz pomarańczowy kierunkowskaz z boku.
# Kogut miga tylko od 2. do 5. sekundy – wiemy więc dokładnie, kiedy powinien być alarm.
#
# Do czego: do testów (tests/test_detect.py) i do sprawdzenia programu, gdy nie
# ma prawdziwych nagrań. Uwaga: model YOLO nie rozpozna szarego prostokąta jako
# samochodu, więc z modelem ten film da 0 alarmów – to poprawne zachowanie.
#
# Uruchomienie:  python scripts/make_synthetic_video.py videos/synthetic.mp4
# =============================================================================

import sys
from pathlib import Path

import cv2                               # OpenCV – rysowanie prostokątów i zapis filmu
import numpy as np                       # NumPy – tworzenie pustego obrazu

# Rozmiar klatki i położenie elementów: (lewo, góra, prawo, dół) w pikselach.
WIDTH, HEIGHT = 640, 360
VEHICLE = (250, 160, 390, 260)
BEACON_LEFT = (285, 145, 315, 160)
BEACON_RIGHT = (325, 145, 355, 160)
BLINKER = (100, 300, 115, 310)


# Rysuje jedną klatkę dla chwili t (w sekundach). Wyjście: obraz.
def draw_frame(t, beacon_start_s, beacon_end_s):
    frame = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)     # ciemnoszare tło
    cv2.rectangle(frame, (0, 220), (WIDTH, HEIGHT), (80, 80, 80), -1)          # „droga” (-1 = wypełniony)
    cv2.rectangle(frame, VEHICLE[:2], VEHICLE[2:], (200, 200, 200), -1)          # „pojazd”
    cv2.rectangle(frame, (VEHICLE[0], 140), (VEHICLE[2] - 20, VEHICLE[1]), (180, 180, 180), -1)  # „dach”
    if beacon_start_s <= t < beacon_end_s:
        left_on = int(t * 8) % 2                         # zmienia się 8 razy na sekundę → 4 mignięcia/s
        left, right = ((255, 60, 0), (40, 40, 90)) if left_on else ((90, 40, 40), (0, 0, 255))
        cv2.rectangle(frame, BEACON_LEFT[:2], BEACON_LEFT[2:], left, -1)         # niebieska lampa
        cv2.rectangle(frame, BEACON_RIGHT[:2], BEACON_RIGHT[2:], right, -1)      # czerwona lampa
    if int(t * 3) % 2:                                   # kierunkowskaz: 1.5 mignięcia na sekundę
        cv2.rectangle(frame, BLINKER[:2], BLINKER[2:], (0, 170, 255), -1)
    return frame


# Zapisuje cały film na dysk. Wyjście: ścieżka do pliku.
def make_synthetic_video(path, seconds=6.0, fps=30.0, beacon_start_s=2.0, beacon_end_s=5.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    for i in range(int(seconds * fps)):                  # np. 6 s × 30 = 180 klatek
        writer.write(draw_frame(i / fps, beacon_start_s, beacon_end_s))
    writer.release()
    return path


# Przy uruchomieniu z terminala: ścieżka z argumentu albo domyślnie videos/synthetic.mp4.
if __name__ == "__main__":
    print(make_synthetic_video(sys.argv[1] if len(sys.argv) > 1 else "videos/synthetic.mp4"))
