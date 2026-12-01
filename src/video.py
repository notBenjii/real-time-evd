# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Czytanie i zapisywanie filmów. Film to po prostu bardzo dużo zdjęć („klatek”)
# wyświetlanych szybko po sobie, np. 30 na sekundę (to jest FPS – klatki na sekundę).
#   - read_frames() rozpakowuje film na pojedyncze klatki (obrazy),
#   - VideoWriter składa klatki z powrotem w film MP4.
# Używa biblioteki PyAV (w kodzie: „av”), która korzysta z programu FFmpeg.
#
# Kto z niego korzysta: src/detect.py (czyta film wejściowy, zapisuje annotated.mp4).
# =============================================================================

import av                                # PyAV – dekodowanie i kodowanie wideo


# Oddaje klatki filmu po kolei, jedna po drugiej (to tzw. generator – słowo „yield” niżej).
# Jeśli film jest szerszy niż max_width (np. 1920 > 1280), klatki są zmniejszane – szybciej się liczy.
# Dla każdej klatki oddaje: numer, czas w sekundach, obraz, FPS filmu i skalę zmniejszenia.
def read_frames(path, max_width):
    with av.open(str(path)) as container:                  # otwórz plik wideo
        stream = container.streams.video[0]                # pierwsza ścieżka obrazu w pliku
        stream.thread_type = "AUTO"                        # rozpakowuj na kilku rdzeniach procesora naraz
        fps = float(stream.average_rate or 30)             # klatki na sekundę (gdy brak informacji – 30)
        for index, frame in enumerate(container.decode(stream)):
            scale = 1.0
            if frame.width > max_width:
                scale = frame.width / max_width            # np. 1920 / 1280 = 1.5
                height = round(frame.height / scale / 2) * 2   # wysokość proporcjonalnie (liczba parzysta)
                frame = frame.reformat(width=max_width, height=height)
            image = frame.to_ndarray(format="bgr24")       # klatka → tablica pikseli (kolory B, G, R)
            time_s = frame.time if frame.time is not None else index / fps
            yield index, time_s, image, fps, scale         # „yield” = oddaj tę klatkę i czekaj na prośbę o następną


# Ile klatek ma film (do paska postępu). Niektóre pliki tego nie podają – wtedy 0.
def count_frames(path):
    with av.open(str(path)) as container:
        return container.streams.video[0].frames


# Zapis filmu MP4 z klatek. Kodek „libx264” (H.264) odtwarza każda przeglądarka.
class VideoWriter:
    def __init__(self, path, fps, width, height):
        self.container = av.open(str(path), "w")           # "w" = otwórz do zapisu
        self.stream = self.container.add_stream("libx264", rate=round(fps))
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"                    # najbardziej zgodny format pikseli
        # preset = szybkość kompresji, crf = jakość (mniej = lepsza jakość, większy plik).
        self.stream.options = {"preset": "veryfast", "crf": "23"}

    # Dopisuje jedną klatkę (obraz) do filmu.
    def write(self, image):
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        for packet in self.stream.encode(frame):           # kompresja może oddać 0, 1 lub więcej „paczek”
            self.container.mux(packet)                     # wpisz paczkę do pliku

    # Kończy zapis: wypycha resztę paczek z kodera i zamyka plik.
    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
