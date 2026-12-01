# real-time-evd

Wykrywanie **aktywnych** pojazdów uprzywilejowanych (włączony, migający kogut) na nagraniach
z kamery samochodowej. Intel Edge AI Challenge. Cała inferencja lokalnie przez **Intel OpenVINO**.

> README jest uzupełniane etapami (instalacja, dane, trening, eksport, uruchomienie, ewaluacja,
> „Jak podpiąć część A”, „Jak dodać nową klasę”).

## Instalacja (Mac, rozwój i trening)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
```

PyCharm: *Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter →
Virtualenv → Existing →* `.venv/bin/python`.

## Instalacja (laptop Intel, Ubuntu, tylko uruchamianie)

```bash
bash scripts/setup_laptop.sh
```

## Duże pliki (poza gitem)

| Katalog    | Zawartość                                    | Skąd                            |
|------------|----------------------------------------------|---------------------------------|
| `models/`  | modele OpenVINO IR (`.xml` + `.bin`)         | `python -m src.train.export`    |
| `videos/`  | filmy wejściowe i testowe                    | dysk zespołu                    |
| `outputs/` | wyniki przebiegów (wideo, JSONL, stats.json) | generowane                      |

## Pierwsze uruchomienie (Mac)

```bash
source .venv/bin/activate
python -m src.train.export --weights yolo11n.pt          # tymczasowy detektor COCO -> models/
python scripts/make_synthetic_video.py                   # videos/synthetic.mp4 (kogut 2–5 s)
python -m src.pipeline.run_video videos/synthetic.mp4    # wynik w outputs/<film>_<czas>/
```

Wynik: `annotated.mp4` (H.264, FPS na obrazie), `frames.jsonl` (jedna linia na klatkę),
`stats.json` (FPS, czasy etapów, lejek kaskady), `config_used.yaml`.
Wideo jest dekodowane i kodowane przez PyAV (H.264, bez systemowego ffmpeg).

**Rozdzielczość robocza:** pipeline pracuje na klatce zmniejszonej do maks. `video.work_width x
work_height` (domyślnie 1920x1080; mniejszych nie powiększamy). JSONL ma ramki w pikselach oryginału,
wideo wyjściowe jest w rozdzielczości roboczej. Progi przestrzenne w configu są podane dla 1080p
i skalowane funkcją `px()`. Dekodowanie: `video.decode` = auto / hw / sw (backend w logu i stats.json).

**Tryby (`--mode`):**

| tryb | do czego | |
|---|---|---|
| `benchmark` (domyślny) | **oficjalny pomiar FPS**: bez podglądu, maksymalna szybkość | wideo + JSONL + stats.json |
| `live` | demo: okno podglądu (spacja = pauza, q = wyjście), `--pace realtime\|max` | plik też zapisywany |
| `replay` | plan B na demo: odtwarza `outputs/<przebieg>/annotated.mp4` (albo `latest`) | |

```bash
python -m src.pipeline.run_video videos/film.mp4 --mode live --pace realtime
python -m src.pipeline.run_video latest --mode replay
```

Opcje CLI: `--device GPU` (wszystkie modele) albo `--device vehicle_model=GPU --device lightbar_model=NPU`,
`--no-video`, `--max-frames N`, `--set klucz=wartość` (np. `--set temporal.on_delay_s=0.2`).

## Frontend (przeglądarka)

```bash
streamlit run app/streamlit_app.py        # potem http://localhost:8501 (tylko lokalnie, offline)
```

Zakładka **Analiza**: film z `videos/` albo upload → ustawienia w panelu bocznym (urządzenie
OpenVINO per model, progi kaskady, on/off_delay_s, verify_interval_s, co rysować) → **Analizuj**:
pasek postępu i podgląd co N-tą klatkę w przeglądarce (albo *tryb benchmarku* bez podglądu
= uczciwy FPS). Wyniki: wideo, wykres alarmu i pewności w czasie, lejek kaskady, czasy etapów,
KPI (gdy jest `labels/<film>.json`), maska statyczna, pobieranie JSONL/wideo; wcześniejsze
przebiegi z `outputs/` bez ponownego liczenia. Przycisk **Otwórz podgląd na żywo (okno)**
uruchamia tryb live w osobnym procesie.

## Ewaluacja KPI

```bash
python scripts/label_intervals.py videos/film.mp4     # oznacz przedziały migania -> labels/film.json
python -m src.pipeline.run_video videos/film.mp4      # przebieg -> outputs/film_<czas>/
python scripts/eval_video.py latest                   # albo: outputs/* --json outputs/eval.json
```

`labels/<film>.json`: `category` (`positive` / `negative` / `hard_negative_dashcam`) i lista
`intervals` (`start_s`, `end_s`, opcjonalnie `first_flash_s`). Tabela: P, R, F1 per klatka, odsetek
fałszywych alarmów (FA%), fałszywe epizody alarmu, TTAL [ms] od pierwszego błysku, pominięte przedziały,
FPS całego pipeline'u (w wierszach zbiorczych – najgorszy). `evaluation.boundary_tolerance_s` w configu
pozwala nie liczyć klatek tuż przy granicach przedziałów. Syntetyczny film
(`scripts/make_synthetic_video.py`) od razu zapisuje swoje etykiety.

## Architektura (kaskada)

```
klatka -> BeaconSource (część A) -> tracker IoU -> klasyfikator cech: NO / UNSURE / YES
          NO      -> odrzucony (sieć się nie uruchamia)
          UNSURE  -> YOLO na wycinku pod kogutem -> alarm tylko przy pojeździe na dachu
          YES     -> alarm; YOLO daje box_2d (opcjonalne weto); brak pojazdu -> box szacowany z koguta
       -> histereza per track (on_delay_s / off_delay_s) -> grupowanie świateł w pojazdy -> JSONL
```

## Jak wywołać nas z pętli części A

Część A prowadzi pętlę i woła nas na **każdej** klatce, także z pustą listą kandydatów.
Klatka idzie przez referencję i nie jest modyfikowana. Najprościej dekodować naszym
`VideoReader` (wątek w tle, dekodowanie sprzętowe, 4K -> 1080p, obrót, 10-bit):

```python
from src.api import EmergencyVerifier, OutputWriter
from src.config import load_config
from src.pipeline.video_io import VideoReader

config = load_config()
reader = VideoReader("videos/film.mp4", config["video"])        # klatki ROBOCZE BGR uint8
verifier = EmergencyVerifier(config, fps=reader.info.fps, scale=reader.info.scale)
writer = OutputWriter(config, "videos/film.mp4", fps=reader.info.fps)   # wideo + JSONL + stats.json
for frame_id, timestamp_s, frame in reader:
    candidates = moj_filtr(frame, frame_id, timestamp_s)        # list[BeaconCandidate], piksele TEJ klatki
    result = verifier.process(frame, frame_id, timestamp_s, candidates)
    writer.write(frame, result)                                 # JSONL w pikselach ORYGINAŁU
reader.close()
writer.close(verifier.stats())
```

**Maska statyczna** (OSD z datą/prędkością wykrywane automatycznie w pierwszych sekundach,
dolny pas kadru z maską auta, prostokąty z configu): `verifier.static_mask.array`
(uint8, 255 = pomijaj). Kandydatów w masce i tak odrzucamy. Miganie liczcie dla **śledzonych
plam** (`src.tracking.tracker.IoUTracker`), nie dla stałych pikseli – kamera się rusza.

Własne dekodowanie (np. PyAV) też działa: wtedy `scale` = (szerokość oryginału / szerokość
podanej klatki, to samo dla wysokości), a `fps` ze strumienia.

`BeaconCandidate.features` przyjmuje zwykły dict: klucze standardowe (`flicker_score`,
`frequency_hz`, `color`, `brightness`, `blob_area`, `duration_s`) – brakujące = `None`;
pozostałe (np. `crest_factor`, `halo_saturation`) trafiają do `features.extra`.

Zapas / testy bez części A: `BeaconSource` (atrapa lub klasa z `src/beacon_a/`, patrz
`src/beacon_a/README.md`) wpięta przez `beacon.source` w `config.yaml` i nasza pętla
`python -m src.pipeline.run_video`.

## Jak dodać nową klasę (np. `lightbar`)

1. `data/class_map.yaml` – zmapuj klasy źródłowe na nową nazwę.
2. Oznacz ją na **wszystkich** zdjęciach, gdzie występuje (także w starych danych).
3. Trening od naszych poprzednich wag, eksport: `python -m src.train.export ...`.
4. `config.yaml`: dopisz do `classes.names` (id z modelu), zaktualizuj `num_model_classes`
   i przypisz rolę w `classes.roles` (`vehicle` / `lightbar` / `suppress`).
5. `python scripts/check_env.py` sprawdzi zgodność liczby klas. Zero zmian w kodzie.

## Testy

```bash
python -m pytest -q
python scripts/check_env.py
bash scripts/offline_smoke_test.sh
```
