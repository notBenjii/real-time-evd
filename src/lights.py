# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Ten plik szuka na filmie MIGAJĄCYCH kolorowych świateł (niebieskich, czerwonych,
# pomarańczowych) – takich jak kogut karetki czy policji. Nie używa do tego żadnej
# „sztucznej inteligencji”, tylko prostych reguł o kolorach i jasności pikseli.
#
# Jak to działa, w trzech krokach (dla każdej klatki filmu):
#   1. Szuka na obrazie kolorowych plamek, które wyglądają jak świecąca lampa.
#   2. Łączy plamki z kolejnych klatek w „ślady” (ta sama lampa w czasie).
#   3. Patrzy, jak jasność każdego śladu zmienia się w czasie: jeśli miga
#      równo i szybko (2–12 razy na sekundę) – to prawdopodobnie kogut.
#
# Kto z niego korzysta: plik src/detect.py (główna pętla) tworzy LightDetector
# i dla każdej klatki woła jego metodę update().
# Skąd bierze ustawienia: z sekcji „lights” w pliku config.yaml.
# =============================================================================

# „import” = dołączenie gotowych narzędzi napisanych przez kogoś innego.
import math                              # funkcje matematyczne, np. odległość między punktami
from collections import deque            # „kolejka z limitem” – pamięta tylko N ostatnich wartości
from dataclasses import dataclass        # skrót do tworzenia prostych „pudełek na dane”

import cv2                               # OpenCV – biblioteka do obróbki obrazów (kolory, kształty)
import numpy as np                       # NumPy – szybkie liczenie na dużych tablicach liczb

# --- Stałe: liczby, które się nie zmieniają (nie trzeba ich stroić w configu) ---
# Progi do decyzji „światło zapalone / zgaszone”, jako ułamek różnicy między
# najciemniejszą a najjaśniejszą chwilą danej lampy (0 = najciemniej, 1 = najjaśniej).
# Dwa różne progi (0.6 i 0.3) chronią przed „drganiem”: lampa musi wyraźnie
# rozbłysnąć, żeby uznać ją za zapaloną, i wyraźnie zgasnąć, żeby uznać ją za zgaszoną.
EDGE_HIGH, EDGE_LOW, EDGE_MIDDLE = 0.6, 0.3, 0.45
# Jeśli jasność lampy prawie się nie zmienia (różnica mniejsza niż 0.05), to nie miga –
# to stałe światło (słońce, latarnia, światło STOP).
STEADY_RANGE = 0.05
# Ile co najmniej klatek historii potrzeba, żeby w ogóle oceniać miganie.
MIN_SAMPLES = 8
# Długość „siatki” do analizy częstotliwości (patrz spectral_purity na dole pliku).
FFT_LENGTH = 64


# „@dataclass” + „class Light” = przepis na pudełko z danymi o JEDNYM wykrytym świetle.
# To pudełko oddajemy na zewnątrz (do src/detect.py).
@dataclass
class Light:
    track_id: int      # numer śladu – ta sama lampa ma ten sam numer w kolejnych klatkach
    color: str         # kolor: "blue", "red" albo "amber" (pomarańczowy)
    box: tuple         # prostokąt wokół lampy: (lewo, góra, prawo, dół) w pikselach klatki
    hz: float          # ile razy na sekundę miga (herce, Hz)
    score: float       # pewność od 0 do 1, że to kogut (1 = na pewno)


# „class Track” = przepis na „ślad”, czyli pamięć o jednej lampie w czasie.
# Ślad pamięta, gdzie lampa była, jak się przesuwa i jak jasna była w ostatnich klatkach.
class Track:
    # __init__ to „konstruktor” – kod uruchamiany raz, gdy tworzymy nowy ślad.
    # Dostaje: numer śladu, kolor, „plamkę” (blob) z pierwszej klatki i długość historii.
    def __init__(self, track_id, color, blob, history_len):
        self.id = track_id                     # „self.” = to jest cecha TEGO konkretnego śladu
        self.color = color
        # Plamka to krotka (zestaw) 7 wartości – rozpakowujemy ją do osobnych pól:
        # środek x, środek y, szerokość, wysokość, jasność poświaty, ile koloru dookoła, czy ma biały rdzeń.
        self.x, self.y, self.w, self.h, self.halo_value, self.surroundings, has_core = blob
        # Ile razy lampę widzieliśmy i ile razy miała prześwietlony biały środek.
        self.seen, self.core_seen = 1, int(has_core)
        # O ile lampa przesunęła się w ostatniej klatce (w poziomie dx, w pionie dy).
        self.dx = self.dy = 0.0
        # Historia jasności z ostatnich klatek; starsze wartości same wypadają.
        self.brightness = deque(maxlen=history_len)
        # Przez ile klatek z rzędu lampy NIE znaleźliśmy (np. przerwa między błyskami).
        self.dark_frames = 0
        self.hz = 0.0          # policzona częstotliwość migania
        self.score = 0.0       # policzona pewność, że to kogut


# Główna klasa tego pliku: „wykrywacz świateł”. Jeden na cały film.
class LightDetector:
    # Konstruktor: cfg = ustawienia z config.yaml (sekcja lights), fps = klatki na sekundę filmu.
    def __init__(self, cfg, fps):
        self.cfg = cfg
        self.fps = fps
        # Długość historii w klatkach: np. 0.9 s × 30 klatek/s = 27 klatek (ale nie mniej niż 8).
        self.history_len = max(MIN_SAMPLES, round(cfg["history_s"] * fps))
        # Po ilu „ciemnych” klatkach zapominamy lampę: np. 0.6 s × 30 = 18 klatek.
        self.max_dark = max(2, round(cfg["max_dark_s"] * fps))
        # „Pędzel” w kształcie koła – użyjemy go, żeby „pogrubić” białe rdzenie lamp
        # i sprawdzić, czy kolorowa poświata leży TUŻ obok rdzenia.
        size = 2 * cfg["core_radius_px"] + 1
        self.core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        self.tracks = []       # lista wszystkich śledzonych lamp (na początku pusta)
        self.next_id = 1       # numer, który dostanie następna nowa lampa

    # NAJWAŻNIEJSZA METODA: dostaje jedną klatkę filmu (obraz), oddaje listę świateł (Light).
    def update(self, frame):
        # 1) Zmniejszamy klatkę i wycinamy poziomy pas (bez nieba u góry i maski auta u dołu).
        small, scale, top = self._analysis_band(frame)
        # 2) Zamieniamy kolory z BGR (niebieski-zielony-czerwony) na HSV:
        #    H = odcień (jaki to kolor), S = nasycenie (jak „intensywny”), V = jasność.
        #    W HSV łatwiej powiedzieć „szukam mocnego niebieskiego”.
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # 3) „Rdzenie”: piksele prawie białe i bardzo jasne – środek świecącej diody.
        #    inRange zwraca czarno-biały obraz: biały tam, gdzie warunek jest spełniony.
        core = cv2.inRange(hsv, (0, 0, self.cfg["core_min_value"]), (180, self.cfg["core_max_saturation"], 255))
        # 4) Pogrubiamy rdzenie pędzlem – to „okolica rdzenia”.
        near_core = cv2.dilate(core, self.core_kernel)
        # 5) Dla każdego koloru osobno (blue, red, amber):
        for color, hue_ranges in self.cfg["hue"].items():
            # „Poświata”: piksele w danym kolorze, dość nasycone i jasne.
            halo = self._color_mask(hsv, hue_ranges, self.cfg["halo_min_saturation"], self.cfg["halo_min_value"])
            # „Silny kolor”: bardzo nasycone i bardzo jasne – dioda bez białego środka (np. w dzień).
            strong = self._color_mask(hsv, hue_ranges, self.cfg["strong_min_saturation"], self.cfg["strong_min_value"])
            # Plamki-kandydaci = (poświata TUŻ przy białym rdzeniu) LUB silny kolor.
            spots = cv2.bitwise_or(cv2.bitwise_and(halo, near_core), strong)
            # Znajdujemy pojedyncze plamki i przypisujemy je do istniejących śladów.
            self._match(color, self._find_blobs(spots, halo, core, hsv))
            # Każdemu śladowi tego koloru dopisujemy do historii jego jasność w tej klatce
            # (także gdy lampa akurat zgasła – wtedy jasność ≈ 0, i o to chodzi).
            for track in self.tracks:
                if track.color == color:
                    track.brightness.append(self._brightness(track, halo, core))
        # 6) Wyrzucamy ślady, których nie widzieliśmy zbyt długo.
        self.tracks = [t for t in self.tracks if t.dark_frames <= self.max_dark]
        # 7) Każdemu śladowi liczymy pewność „to kogut”.
        for track in self.tracks:
            self._score(track)
        # 8) Oddajemy tylko ślady z pewnością większą od zera, w pikselach ORYGINALNEJ klatki.
        return [self._to_light(t, scale, top) for t in self.tracks if t.score > 0]

    # Zmniejsza klatkę (szybsze liczenie) i wycina pas analizy.
    # Wejście: pełna klatka. Wyjście: wycinek, skala zmniejszenia, gdzie wycinek się zaczyna (góra).
    def _analysis_band(self, frame):
        height, width = frame.shape[:2]                       # wymiary klatki w pikselach
        scale = min(1.0, self.cfg["analysis_width"] / width)  # np. 640 / 1280 = 0.5 (nigdy nie powiększamy)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        top = round(self.cfg["band_top"] * small.shape[0])        # np. 15% od góry
        bottom = round(self.cfg["band_bottom"] * small.shape[0])  # np. 72% od góry
        return small[top:bottom], scale, top                  # [top:bottom] = tylko wiersze od-do

    # Czarno-biała „maska”: biały tam, gdzie piksel ma dany kolor (odcień w podanych zakresach),
    # jest odpowiednio nasycony i jasny. Czerwony ma DWA zakresy odcienia (koło kolorów się zawija).
    def _color_mask(self, hsv, hue_ranges, min_saturation, min_value):
        mask = None
        for low, high in hue_ranges:
            part = cv2.inRange(hsv, (low, min_saturation, min_value), (high, 255, 255))
            # Pierwszy zakres – bierzemy jak jest; kolejne – „dosypujemy” (bitwise_or = LUB).
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        return mask

    # Z czarno-białej maski wyciąga pojedyncze plamki i opisuje każdą z nich.
    # Wyjście: lista plamek (x, y, szer., wys., jasność poświaty, ile koloru dookoła, czy ma rdzeń).
    def _find_blobs(self, spots, halo, core, hsv):
        blobs = []
        # Największa dopuszczalna plamka (np. 2% obszaru) – większe to raczej niebo, dach, reklama.
        max_area = self.cfg["max_area_fraction"] * spots.shape[0] * spots.shape[1]
        # findContours = znajdź obrysy białych kształtów na masce.
        contours, _ = cv2.findContours(spots, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)            # prostokąt wokół kształtu
            if not self.cfg["min_area"] <= w * h <= max_area:  # za mała albo za duża – pomijamy
                continue
            halo_box = halo[y:y + h, x:x + w]                 # fragment maski poświaty w tym prostokącie
            if cv2.countNonZero(halo_box) == 0:               # brak kolorowej poświaty – to nie lampa
                continue
            # Średnia jasność (V) pikseli poświaty – świecąca lampa jest jaśniejsza niż np. lakier.
            value = cv2.mean(hsv[y:y + h, x:x + w], mask=halo_box)[2]
            # Czy w środku jest prześwietlony biały rdzeń?
            has_core = cv2.countNonZero(core[y:y + h, x:x + w]) > 0
            blobs.append((x + w / 2, y + h / 2, w, h, value, self._surroundings(halo, x, y, w, h), has_core))
        return blobs

    # „Izolacja”: jaka część pierścienia WOKÓŁ plamki ma ten sam kolor.
    # Lampa = mała, samotna plamka (wynik bliski 0). Niebo, dach, karoseria = dużo koloru dookoła.
    def _surroundings(self, halo, x, y, w, h):
        pad = max(6, 2 * max(w, h))                           # szerokość pierścienia
        x0, y0 = max(0, x - pad), max(0, y - pad)             # max(0, …) – nie wychodzimy poza obraz
        x1, y1 = min(halo.shape[1], x + w + pad), min(halo.shape[0], y + h + pad)
        ring = (x1 - x0) * (y1 - y0) - w * h                  # pole pierścienia = duży prostokąt − plamka
        inside = cv2.countNonZero(halo[y:y + h, x:x + w])
        # (kolor w dużym prostokącie − kolor w plamce) / pole pierścienia; zabezpieczenie przed dzieleniem przez 0
        return (cv2.countNonZero(halo[y0:y1, x0:x1]) - inside) / ring if ring > 0 else 0.0

    # Łączy plamki z tej klatki ze śladami z poprzednich klatek („to ta sama lampa”).
    def _match(self, color, blobs):
        free = list(blobs)                                    # plamki jeszcze nieprzypisane
        for track in [t for t in self.tracks if t.color == color]:
            # Gdzie lampa POWINNA teraz być: poprzednia pozycja + ostatni ruch.
            px, py = track.x + track.dx, track.y + track.dy
            # Jak daleko może być plamka, żeby uznać ją za tę samą lampę (w pikselach).
            limit = max(self.cfg["match_distance_px"], 1.5 * max(track.w, track.h))
            # Najbliższa wolna plamka (math.hypot = odległość w linii prostej).
            best = min(free, key=lambda b: math.hypot(b[0] - px, b[1] - py), default=None)
            if best is not None and math.hypot(best[0] - px, best[1] - py) <= limit:
                # Znaleziona – aktualizujemy ślad nowymi danymi.
                free.remove(best)
                track.dx, track.dy = best[0] - track.x, best[1] - track.y
                track.x, track.y, track.w, track.h = best[:4]
                # „0.7 × stare + 0.3 × nowe” = wygładzanie: jedna dziwna klatka nie zmienia wszystkiego.
                track.halo_value = 0.7 * track.halo_value + 0.3 * best[4]
                track.surroundings = 0.7 * track.surroundings + 0.3 * best[5]
                track.seen += 1
                track.core_seen += int(best[6])
                track.dark_frames = 0
            else:
                # Nie znaleziona (np. lampa zgasła między błyskami) – przesuwamy ślad
                # tam, gdzie powinien być, i liczymy kolejną „ciemną” klatkę.
                track.x, track.y = px, py
                track.dark_frames += 1
        # Plamki, które do nikogo nie pasowały, zaczynają nowe ślady.
        for blob in free:
            self.tracks.append(Track(self.next_id, color, blob, self.history_len))
            self.next_id += 1

    # Jasność śladu w tej klatce: jaka część małego okienka wokół lampy świeci
    # (poświata + biały rdzeń). Liczba od 0 (ciemno) w górę.
    def _brightness(self, track, halo, core):
        half_w, half_h = max(3, int(0.75 * track.w + 1)), max(3, int(0.75 * track.h + 1))
        x0, x1 = max(0, int(track.x) - half_w), min(halo.shape[1], int(track.x) + half_w + 1)
        y0, y1 = max(0, int(track.y) - half_h), min(halo.shape[0], int(track.y) + half_h + 1)
        if x1 <= x0 or y1 <= y0:
            # Okienko wyszło poza obraz – lampa wyjechała z kadru, ślad do usunięcia.
            track.dark_frames = self.max_dark + 1
            return 0.0
        lit = cv2.countNonZero(halo[y0:y1, x0:x1]) + cv2.countNonZero(core[y0:y1, x0:x1])
        return lit / ((x1 - x0) * (y1 - y0))

    # Liczy pewność „to kogut” (track.score) na podstawie historii jasności.
    def _score(self, track):
        values = np.array(track.brightness, dtype=np.float32)  # historia jako tablica liczb
        track.hz, track.score = 0.0, 0.0                        # domyślnie: nie kogut
        # Za mało historii albo jasność stała → nie oceniamy (zostaje 0).
        if len(values) < MIN_SAMPLES or values.max() - values.min() < STEADY_RANGE:
            return
        track.hz = blink_frequency(values, self.fps)
        # Jaką część czasu lampa świeciła? Kogut miga, więc świeci mniej więcej połowę czasu.
        on_share = np.mean(values > values.min() + EDGE_MIDDLE * (values.max() - values.min()))
        # Miganie za wolne (np. kierunkowskaz ~1.5 Hz) albo za szybkie, albo świeci prawie cały czas → odpada.
        if not self.cfg["min_hz"] <= track.hz <= self.cfg["max_hz"] or on_share > 0.9:
            return
        # Pewność to iloczyn kilku „ocen cząstkowych”, każda od 0 do 1.
        # Mnożenie znaczy: jeśli którakolwiek jest słaba, cały wynik jest słaby.
        maturity = len(values) / self.history_len               # czy obserwujemy lampę wystarczająco długo
        evenness = self._evenness(values)                       # czy miga równo (regularnie)
        low, high = self.cfg["halo_value_range"][track.color]
        brightness = min(1.0, max(0.15, (track.halo_value - low) / (high - low)))  # czy poświata jest jasna
        fading = max(0.0, 1.0 - track.dark_frames / self.max_dark)  # słabnie, gdy lampa długo nie widziana
        track.score = maturity * evenness * brightness * fading * self._looks_like_lamp(track)

    # Czy plamka WYGLĄDA jak lampa (a nie jak niebo, dach czy czerwony lakier)?
    def _looks_like_lamp(self, track):
        cfg = self.cfg
        ok, span = cfg["isolation"]
        # Samotna plamka → 1; plamka otoczona tym samym kolorem → bliżej 0.1.
        isolated = min(1.0, max(0.1, 1.0 - (track.surroundings - ok) / span))
        small, big = cfg["lamp_size_px"]
        # Bardzo małe plamki (2–3 piksele) to często szum kompresji → niższa ocena.
        size = min(1.0, max(0.3, (max(track.w, track.h) - small) / (big - small)))
        # Czerwona plamka, która prawie nigdy nie ma białego rdzenia = raczej lakier niż lampa.
        paint = track.color == "red" and track.core_seen / track.seen < cfg["red_min_core_share"]
        return isolated * size * (cfg["red_without_core_factor"] if paint else 1.0)

    # Czy miga RÓWNO? Dla krótkiej historii nie da się tego rzetelnie ocenić → ostrożne 0.6.
    def _evenness(self, values):
        if self.fps / len(values) > self.cfg["fft_max_resolution_hz"]:
            return 0.6
        purity = spectral_purity(values, self.fps, self.cfg["strobe_band_hz"])
        # Zamiana „czystości” (0..1) na ocenę: poniżej 0.3 słabo, od 0.6 w górę – pełna ocena.
        return min(1.0, max(0.15, (purity - 0.3) / 0.3))

    # Zamienia ślad na pudełko Light, przeliczając współrzędne z małego wycinka na pełną klatkę.
    def _to_light(self, track, scale, top):
        x0 = (track.x - track.w / 2) / scale                   # lewa krawędź
        y0 = (track.y - track.h / 2 + top) / scale             # górna krawędź (+ przesunięcie pasa)
        box = (x0, y0, x0 + track.w / scale, y0 + track.h / scale)
        return Light(track.id, track.color, box, track.hz, track.score)


# --- Funkcje pomocnicze (nie należą do żadnej klasy) ---

# Ile razy na sekundę lampa miga. Wejście: historia jasności i liczba klatek na sekundę.
# Liczymy momenty „zapaliła się” i „zgasła”; między dwoma takimi momentami mija pół mignięcia.
def blink_frequency(values, fps):
    low, spread = values.min(), values.max() - values.min()
    high_level, low_level = low + EDGE_HIGH * spread, low + EDGE_LOW * spread
    is_on = values[0] >= low + EDGE_MIDDLE * spread         # stan na początku historii
    changes = []                                            # numery klatek, w których stan się zmienił
    for i, value in enumerate(values):                      # enumerate = (numer, wartość) po kolei
        if not is_on and value >= high_level:
            is_on = True
            changes.append(i)
        elif is_on and value <= low_level:
            is_on = False
            changes.append(i)
    if len(changes) < 2:                                    # mniej niż 2 zmiany = brak migania
        return 0.0
    # (liczba półokresów) × fps / (2 × liczba klatek między pierwszą a ostatnią zmianą)
    return (len(changes) - 1) * fps / (2 * (changes[-1] - changes[0]))


# „Czystość widmowa”: jaka część całej zmienności jasności to JEDEN rytm w paśmie kogutów
# (2.2–8 Hz). Przykład: metronom ma czysty rytm (blisko 1), szum drzew na wietrze – nie (blisko 0).
# Technicznie: transformata Fouriera (FFT) rozkłada sygnał na „składowe rytmy” jak korektor w radiu.
def spectral_purity(values, fps, band):
    # Odejmujemy średnią i „łagodzimy brzegi” oknem Hanna (żeby początek/koniec nie udawały rytmu).
    signal = (values - values.mean()) * np.hanning(len(values))
    power = np.abs(np.fft.rfft(signal, FFT_LENGTH)) ** 2    # siła każdego rytmu
    power[0] = 0                                            # pomijamy „rytm zero” (stałą jasność)
    freqs = np.fft.rfftfreq(FFT_LENGTH, 1 / fps)            # jaka częstotliwość odpowiada każdej pozycji
    in_band = np.nonzero((freqs >= band[0]) & (freqs <= band[1]))[0]
    if power.sum() == 0 or len(in_band) == 0:
        return 0.0
    peak = in_band[np.argmax(power[in_band])]               # najsilniejszy rytm w paśmie kogutów
    width = max(1, round(1.5 * FFT_LENGTH / len(values)))   # „szerokość” tego rytmu
    # Siła wokół najsilniejszego rytmu / siła wszystkich rytmów razem.
    return power[max(1, peak - width):peak + width + 1].sum() / power.sum()
