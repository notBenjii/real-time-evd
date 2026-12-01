# Jak to działa – droga danych krok po kroku

Ten dokument opisuje, co się dzieje od kliknięcia przycisku **„Analizuj”** w przeglądarce
do zobaczenia wyniku. Bez żargonu – tam, gdzie pada nazwa pliku, możesz go otworzyć
i przeczytać komentarze przy każdej linijce.

## Mapa projektu

```
real-time-evd/
├── app/streamlit_app.py      ← strona w przeglądarce (przyciski, suwaki, film, wykres)
├── src/
│   ├── detect.py             ← „dyrygent”: prowadzi cały film klatka po klatce
│   ├── lights.py             ← szuka MIGAJĄCYCH kolorowych świateł (bez sztucznej inteligencji)
│   ├── vehicles.py           ← model YOLO: rozpoznaje samochody, autobusy, ciężarówki
│   ├── video.py              ← rozpakowuje film na klatki i składa klatki z powrotem w film
│   └── config.py             ← wczytuje ustawienia z config.yaml
├── config.yaml               ← wszystkie ustawienia (progi, czasy, rozmiary)
├── models/                   ← plik modelu YOLO (nie ma go w repozytorium – robi go scripts/export_model.py)
├── videos/                   ← tu wkładasz filmy do analizy
├── outputs/                  ← tu lądują wyniki (każda analiza w osobnym folderze)
├── scripts/                  ← pomocnicze: sztuczny film testowy, przygotowanie modelu
└── tests/                    ← testy automatyczne
```

## Najpierw: jak w ogóle rozpoznajemy pojazd uprzywilejowany?

Dwa niezależne „świadki” muszą się zgodzić:

1. **Światło miga jak kogut** – kolorowe (niebieskie / czerwone / pomarańczowe), równo,
   2–12 razy na sekundę. To sprawdza `src/lights.py` prostymi regułami o kolorach.
2. **Pod tym światłem jest pojazd** – to sprawdza model YOLO w `src/vehicles.py`.

Tylko światło – mogłoby być słońcem przebijającym przez drzewa.
Tylko pojazd – zwykły samochód bez koguta.
Oba naraz – **ALARM**.

## Krok po kroku

### 1. Otwierasz stronę
Polecenie `python -m streamlit run app/streamlit_app.py` uruchamia mały serwer na Twoim
komputerze. Przeglądarka pod adresem `http://localhost:8501` pokazuje stronę zbudowaną
w `app/streamlit_app.py`.

Przy starcie strona:
- wczytuje ustawienia z `config.yaml` (przez `src/config.py`),
- sprawdza, czy jest plik modelu YOLO; jeśli tak – ładuje go raz i zapamiętuje
  (żeby nie czekać przy każdym kliknięciu),
- pokazuje panel ustawień z lewej (czułość świateł, co którą klatkę podglądać, urządzenie: CPU/GPU/NPU)
  i listę filmów z folderu `videos/`.

### 2. Wybierasz film i klikasz „Analizuj”
Strona wywołuje funkcję `process_video()` z pliku `src/detect.py` i przekazuje jej:
ścieżkę do filmu, ustawienia, gotowy model YOLO oraz małą funkcję, przez którą
`detect.py` będzie meldował postęp (pasek i podgląd).

### 3. Film rozpada się na klatki
`src/video.py` otwiera plik i oddaje klatki **jedna po drugiej** (film 30 klatek/s
ma 30 zdjęć na każdą sekundę). Duże klatki (np. 1920 px szerokości) są od razu
zmniejszane do 1280 px – liczy się szybciej, a dokładność wystarcza.
Razem z obrazem przychodzi: numer klatki, jej czas w sekundach i informacja, ile razy
ją zmniejszono (żeby na końcu podać wyniki w pikselach oryginału).

### 4. Dla każdej klatki: szukanie migających świateł (`src/lights.py`)
1. Klatka jest jeszcze bardziej zmniejszana (640 px) i obcinana do poziomego pasa –
   bez nieba u góry i bez maski własnego auta u dołu.
2. Kolory są zamieniane na zapis „odcień / nasycenie / jasność” – w nim łatwo
   powiedzieć „szukam mocnego niebieskiego”.
3. Szukane są **plamki**: kolorowa poświata tuż obok prześwietlonego białego środka
   (tak wygląda świecąca dioda na nagraniu) albo bardzo intensywny kolor.
4. Plamki z kolejnych klatek są łączone w **ślady** – „ta sama lampa w czasie”
   (najbliższa plamka w okolicy miejsca, gdzie lampa powinna być).
5. Każdy ślad pamięta swoją jasność z ostatnich ~0.9 s. Z tej historii liczone jest:
   - **jak często miga** (Hz) – kogut 2–12 razy/s, kierunkowskaz ~1.5 (odpada),
     światło STOP czy słońce wcale (odpada),
   - **jak równo miga** – kogut ma rytm jak metronom, drgające liście – chaos,
   - **czy wygląda jak lampa** – mała samotna plamka (a nie kawałek nieba), jasna poświata
     (a nie odblask na lakierze), czerwona z białym środkiem (a nie czerwona karoseria).
6. Z tego wychodzi **pewność od 0 do 1**. Dalej idą światła z pewnością co najmniej
   `min_score` (domyślnie 0.3 – ustawiasz suwakiem „Czułość świateł”).

### 5. Sprawdzenie, czy pod światłem stoi pojazd (`src/detect.py` + `src/vehicles.py`)
- Jeśli coś miga, model YOLO ogląda **całą klatkę** – najwyżej 2 razy na sekundę
  (to oszczędza dużo obliczeń; między sprawdzeniami używamy ostatniego wyniku).
- YOLO zwraca listę samochodów / autobusów / ciężarówek z ramkami i pewnością.
- Dla każdego światła szukamy pojazdu, którego **górna część** jest pod tym światłem
  (kogut jest na dachu).
- Pewność alarmu = pewność światła × pewność YOLO. Kilka lamp na jednym aucie = jeden pojazd.
- Gdy nie ma pliku modelu: program zgaduje prostokąt pojazdu pod światłem
  (alarm opiera się wtedy tylko na świetle – mniej dokładnie, w aplikacji widać ostrzeżenie).

### 6. Decyzja: alarm czy nie
Jeśli znaleziono pojazd pod migającym światłem – **ALARM** w tej klatce.
Kogut ma krótkie przerwy między błyskami, więc po ostatnim potwierdzeniu alarm trwa
jeszcze 1 sekundę (`alarm.hold_s`) – dzięki temu nie miga w rytm koguta.

### 7. Zapis wyników klatki
- Na **kopii** klatki rysowane są: kolorowe ramki wokół świateł, czerwona ramka wokół
  pojazdu z napisem „uprzywilejowany 0.83”, duży napis **ALARM** i szybkość (FPS).
  Ta klatka trafia do nowego filmu `annotated.mp4`.
- Do pliku `frames.jsonl` dopisywana jest jedna linijka w formacie z regulaminu konkursu, np.:
  ```json
  {"frame_id": 724, "timestamp_s": 24.16, "emergency_active": true,
   "vehicles": [{"confidence": 0.69, "box_2d": [1518.1, 366.8, 1647.4, 498.9]}]}
  ```
  `box_2d` to prostokąt (lewo, góra, prawo, dół) w pikselach **oryginalnego** filmu.
- Strona dostaje meldunek: pasek postępu się przesuwa, a co N-ta klatka pokazuje się w podglądzie.

Kroki 4–7 powtarzają się dla każdej klatki, aż film się skończy.

### 8. Podsumowanie
Po ostatniej klatce `detect.py` zamyka film i zapisuje `stats.json`: ile klatek,
ile sekund trwała analiza, szybkość (klatki/s), ile klatek z alarmem, kiedy pierwszy alarm.
Wszystko leży w `outputs/<nazwa_filmu>_<data-godzina>/`.

### 9. Wynik w przeglądarce
Strona czyta `stats.json` i `frames.jsonl` i pokazuje:
- trzy liczby: szybkość, klatki z alarmem, czas pierwszego alarmu,
- film `annotated.mp4` z ramkami,
- wykres pewności alarmu w czasie (od 0 do 1, klatka po klatce),
- przycisk do pobrania `frames.jsonl`.

Na liście „Wyniki poprzednich analiz” możesz wrócić do każdej wcześniejszej analizy –
bez ponownego liczenia, bo wyniki są już zapisane na dysku.

## Szybki start

```bash
pip install -r requirements-runtime.txt          # biblioteki do działania aplikacji
pip install ultralytics                          # tylko raz, do przygotowania modelu
python scripts/export_model.py yolo11n.pt        # tworzy models/yolo11n_coco_openvino/
python -m streamlit run app/streamlit_app.py     # otwórz http://localhost:8501
python -m pytest -q                              # testy (nie potrzebują modelu)
```

Bez przeglądarki: `python -m src.detect videos/film.mp4` – wynik w `outputs/`.
