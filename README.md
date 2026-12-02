# real-time-evd

Wykrywanie **aktywnych** pojazdów uprzywilejowanych (włączony, migający kogut) na nagraniach
z kamery samochodowej. Intel Edge AI Challenge. Cała inferencja lokalnie przez **Intel OpenVINO**.

Dane, trening i modele: [docs/ML.md](docs/ML.md).

## Prezentacja na laptopie Intel (HP EliteBook 840 G11, Core Ultra 7 165U, Ubuntu)

Przygotowanie (raz, z internetem):
```bash
git pull
bash scripts/get_models.sh            # modele z najnowszego wydania models-* (GitHub Releases)
source .venv/bin/activate
```

Na pokazie (offline):
```bash
bash scripts/pokaz.sh videos/film.mp4           # okno na żywo z wyjaśnieniami (spacja = pauza, q = wyjście)
bash scripts/pokaz.sh videos/film.mp4 plik      # wynik do plików: outputs/pokaz_<film>/annotated.mp4 + frames.jsonl
bash scripts/pokaz.sh videos/film.mp4 fps       # pomiar FPS całego pipeline'u
EVD_PRESET=demo streamlit run app/streamlit_app.py   # frontend w przeglądarce (http://localhost:8501)
```

Film od jury (wynik wymagany regulaminem: wideo z adnotacjami i FPS + JSONL na klatkę):
```bash
python -m src.pipeline.run_video /ścieżka/do/filmu.mp4 --preset demo --out outputs/jury
```

Preset `demo` (`config.yaml -> presets`): pełna klatka (model COCO) i model kogutów na iGPU, CPU dla
części A i dekodowania, tryb powtarzalny (te same decyzje co na Macu – sprawdzone co do bajtu).
Gdy GPU sprawia kłopot: `bash scripts/pokaz.sh videos/film.mp4 cpu`. Pełna próba generalna:
`bash scripts/demo_check.sh` (sekcja niżej).

## Instalacja

Wymagany **Python 3.12** (z nim działa `setup_laptop.sh`; na Windowsie sprawdzony też 3.14 – testy przechodzą).
Dwa zestawy zależności:

- `requirements-runtime.txt` – samo uruchamianie (pipeline, frontend, testy), bez torch/ultralytics;
- `requirements-train.txt` – do tego trening i eksport modeli (torch, ultralytics).

Skrypty `scripts/*.sh` są w bashu: na Linuksie i Macu działają od razu, na Windowsie przez
**Git Bash** (instaluje się razem z Git for Windows). Same polecenia `python …` działają wszędzie.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # gdy blokuje: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-runtime.txt     # albo requirements-train.txt (trening)
python scripts/check_env.py                 # lista urządzeń OpenVINO: CPU / GPU / NPU
```

- Skrypty `.sh` uruchamiaj w Git Bash z katalogu repo, np. `bash scripts/get_models.sh`
  (same wybierają `.venv/Scripts/python.exe`).
- **GPU Intel**: sterownik grafiki Intel (Windows Update albo Intel Driver & Support Assistant).
  **NPU** (Core Ultra): sterownik *Intel NPU Driver* ze strony Intela. Potem `check_env.py` pokazuje GPU/NPU.
- PyCharm: interpreter `.venv\Scripts\python.exe`.

### Linux (Ubuntu i inne)

Laptop Intel do demo (Ubuntu) – jedno polecenie: Python 3.12 przez `uv`, zależności runtime,
a na końcu wypisuje kroki sterowników GPU/NPU, modele i próbę generalną:

```bash
bash scripts/setup_laptop.sh
```

Ręcznie (dowolna dystrybucja z Pythonem 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-runtime.txt     # albo requirements-train.txt (trening)
python scripts/check_env.py
```

Sterowniki GPU/NPU (Ubuntu): `sudo apt-get install -y intel-opencl-icd libze-intel-gpu1 libze1`,
`sudo usermod -aG render,video "$USER"` (wyloguj się); NPU – paczki `.deb` z
https://github.com/intel/linux-npu-driver/releases. Szczegóły wypisuje `setup_laptop.sh`.

### macOS (rozwój i trening)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
```

OpenVINO na Macu liczy tylko na CPU. PyCharm (Linux/Mac): *Settings → Project → Python Interpreter →
Add Interpreter → Add Local Interpreter → Virtualenv → Existing →* `.venv/bin/python`.

## Duże pliki (poza gitem)

| Katalog    | Zawartość                                    | Skąd                            |
|------------|----------------------------------------------|---------------------------------|
| `models/`  | modele OpenVINO IR (`.xml` + `.bin`)         | **`bash scripts/get_models.sh`** (GitHub Releases `models-*`) albo `python -m src.train.export` |
| `runs/`    | raporty treningów (wykresy, `best.pt`)       | `bash scripts/get_models.sh --reports` |
| `videos/`  | filmy wejściowe i testowe                    | dysk zespołu, `python scripts/fetch_videos.py` (linki) |
| `outputs/` | wyniki przebiegów (wideo, JSONL, stats.json) | generowane                      |

Wytrenowane modele (wydanie `models-2026-12-01`): `lightbar_model` (kogut, mAP50 0,79) i
`vehicle_model` (`siren_vehicle`, mAP50 0,81 – na razie bez negatywów, domyślnie dalej COCO).
Nowa wersja modeli = nowe wydanie `models-<data>` (zip `models/` + raporty), nie commit do gita.

## Pierwsze uruchomienie

Po aktywacji `.venv` (Windows: `.venv\Scripts\Activate.ps1`, Linux/Mac: `source .venv/bin/activate`)
polecenia są takie same na każdym systemie (skrypty `.sh` na Windowsie – w Git Bash):

```bash
bash scripts/get_models.sh                              # modele z GitHub Releases -> models/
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

> **Porównania i strojenie tylko w trybie powtarzalnym** (`run_video.py --deterministic`; domyślnie
> w `run_all.sh`, `check_quality.sh`, `tune_thresholds.py`, kroku KPI `demo_check.sh`). Bez niego
> pełna klatka jest odbierana asynchronicznie „gdy gotowa”, więc ten sam film i config dają inne
> zdarzenia przy innym obciążeniu komputera (np. dwa filmy liczone naraz) – zdarzenia na granicy progów
> pojawiają się i znikają, a różnica między wariantami miesza się z szumem. Tryb asynchroniczny zostaje
> do demo i pomiaru FPS.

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

## Ściąga: skrypty do codziennej pracy

| co | polecenie |
|---|---|
| modele z GitHub Releases (samo bierze najnowsze wydanie, pomija gdy już są) | `bash scripts/get_models.sh` (`--reports` = też wykresy treningów, `--force` = pobierz ponownie) |
| nowe filmy z linków | wpisz w `videos/links.txt` → `python scripts/fetch_videos.py` |
| oznaczanie po kolei | `python scripts/label_queue.py` (klawisze: spacja, `+`/`-` tempo, `m` podejrzane, `s`/`e` przedział, `n`/`h` cały film bez koguta, `q`) |
| wszystkie filmy + KPI + arkusze alarmów | `bash scripts/check_quality.sh` (`--variant A/B/C`, `--only a,b`, `--max-frames N`) |
| tylko przebieg (z wideo i wyjaśnieniami) | `bash scripts/run_all.sh` |
| co system uważa za kogut (na nagraniu) | `python -m src.pipeline.run_video videos/film.mp4 --mode live --explain` |
| sama część A | `python scripts/eval_part_a.py videos/a.mp4 videos/b.mp4 [--profile cctv]` |
| negatywy z filmów bez koguta | `python scripts/extract_frames.py` |
| trudne negatywy z fałszywych alarmów → dotrenowanie (całość, ustawienia na górze skryptu) | `bash scripts/hard_negatives.sh` (`--from collect`, `--only review`…) |
| koguty z naszych filmów (odcinki z labels/) → przegląd → dotrenowanie modelu koguta | `python scripts/mine_positives.py collect outputs/all_<czas>`, potem przegląd w Finderze (usuń wycinki BEZ koguta), `python scripts/mine_positives.py apply`, `bash scripts/retrain.sh lightbar --finetune` |
| trening modelu koguta od zera + kontrola przeuczenia + porównanie ze starym (pasek, okno z ramkami na żywo) | `bash scripts/train_ai.sh` (`--from test`, `--only overfit`…) |
| ponowny trening + eksport | `bash scripts/retrain.sh vehicle` (albo `lightbar`, `all`; `--trial`, `--finetune`) |
| podgląd treningu (pasek, czas do końca) | `python scripts/train_progress.py --wait-new` (retrain.sh otwiera sam) |
| liczby na slajdy | `python scripts/presentation_stats.py` → `outputs/presentation/stats_*.md` |

Warianty: **A** = obecny config, **B** = + model kogutów wymagany (mniej fałszywych alarmów),
**C** = B + `on_delay_s: 0.5` (jeszcze mniej fałszywych, późniejszy alarm). Stan prac: `docs/PLAN.md`.

## Strojenie progów i klasyfikator cech (na oznaczonych nagraniach)

```bash
python scripts/tune_thresholds.py                     # siatka z config.yaml -> tuning.grid; wynik: best.yaml
bash scripts/run_all.sh --no-video                    # przebiegi z debug.jsonl
python scripts/collect_features.py outputs/all_<czas>/* --thumbs   # cechy kandydatów -> data/features/*.csv
python scripts/train_feature_classifier.py data/features/features_*.csv   # -> models/feature_classifier/
```

`tune_thresholds.py`: każda kombinacja z `tuning.grid` = przebieg na każdym oznaczonym filmie; wybór
= najwyższe F1 przy ograniczeniach `tuning.max_*` (fałszywe alarmy, TTAL, przegapione przedziały).
Klasyfikator cech: etykiety wstępne z `labels/` (1 = w przedziale migania – słaba, warto przejrzeć
miniatury i poprawić `label` + `label_source: manual`; 0 = pewna). Regresja logistyczna (sklearn
tylko przy treningu) zapisana jako model OpenVINO; włączenie: `feature_classifier.mode: model`.
Ocena przy treningu: podział według filmu (żaden film naraz w treningu i teście).

## Próba generalna na laptopie demo

```bash
bash scripts/setup_laptop.sh && bash scripts/demo_check.sh      # raport: outputs/demo_check_<czas>/report.md
```

System, modele, brak bibliotek treningowych w runtime, smoke test na każdym urządzeniu, FPS sieci
(CPU/GPU/NPU, FP16/INT8), FPS całego pipeline'u w 1080p dla presetów `cpu` / `demo` / `demo_x264` /
`demo_npu` (z zapisem wideo i bez) i KPI na oznaczonych nagraniach. `--quick` = krótsze pomiary.

## Preset na prezentację (laptop Intel)

```bash
python -m src.pipeline.run_video videos/film.mp4 --preset demo      # sieci na iGPU, CPU dla części A
EVD_PRESET=demo bash scripts/check_quality.sh                       # to samo dla skryptów i frontendu
EVD_PRESET=demo streamlit run app/streamlit_app.py
```

Presety to nazwane zestawy nadpisań w `config.yaml -> presets` (nie mylić z `beacon_a.profile` części A).
`demo`: pełna klatka (`car_model.device_full`, COCO) i model kogutów na `GPU`, `vehicle_model`
wyłączony (przy obecnych rolach nie zmienia wyniku – identyczne `frames.jsonl`, a kosztuje pełną
klatkę 640), tryb powtarzalny (`full_frame.async_inference: false`). Skompilowane modele trafiają do
`detector.cache_dir` (`models/.ov_cache`), więc kolejne uruchomienia startują szybciej.
Użyty preset jest zapisywany w `stats.json -> preset`.

## Architektura (kaskada)

```
klatka -> BeaconSource (część A) -> tracker IoU -> klasyfikator cech: NO / UNSURE / YES
          NO      -> odrzucony (sieć się nie uruchamia)
          UNSURE  -> YOLO na wycinku pod kogutem -> alarm tylko przy pojeździe na dachu
          YES     -> alarm; YOLO daje box_2d (opcjonalne weto); brak pojazdu -> box szacowany z koguta
       -> histereza per track (on_delay_s / off_delay_s) -> grupowanie świateł w pojazdy -> JSONL

„pojazd najpierw” (co full_frame.interval_s): YOLO na pełnej klatce -> górne części pojazdów
          -> BeaconSource.focus_rois (czulsze progi, ratuje dzień) + pominięcie YOLO na wycinku,
             gdy kogut leży na dachu znanego pojazdu; asynchronicznie (sieć liczy w tle),
             najlepiej na osobnym urządzeniu: detector.models.vehicle_model.device_full: GPU
stabilne ramki: EMA ramki per pojazd (temporal.box_smoothing), ramka z YOLO ma pierwszeństwo
             przed szacowaną z koguta, świeża detekcja pełnoklatkowa poprawia pozycję
```

**debug.jsonl** (`output.debug_jsonl`): dla każdej klatki z kandydatami i każdego kandydata –
cechy z części A, `feature_score`, strefa, reguły, które zadziałały, źródło wyniku YOLO
(`roi` / `full_frame` / `cache`), powód decyzji i alarm. Do strojenia progów i dla jury
(system jest wytłumaczalny). W `stats.json`: `yolo_full_frame_runs`, `yolo_roi_skipped_known_vehicle`.

## Część A (Pre-AI) w pipeline

Moduł części A (`src/beacon_a/`, `PreAIPipeline`) jest wpięty przez adapter
`src/interface/pre_ai_source.py` (`PreAIBeaconSource`) – **domyślne źródło kandydatów**
(`config.yaml` → `beacon.source`). Adapter woła Pre-AI dla każdej klatki z naszej pętli
(jedno dekodowanie, bez kopii klatki) i zamienia jego tory świateł na `BeaconCandidate`.
Ustawienia: `config.yaml` → `beacon_a` (próg pewności klatki, odbicia, nadpisania `PreAIConfig`).
Atrapa do testów: `--set beacon.source=src.interface.mock_beacon:MockBeaconSource`
(we frontendzie: przełącznik w panelu bocznym). Sam Pre-AI: `python -m src.beacon_a.run_standalone <film>`.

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
    focus = verifier.focus_rois()        # opcjonalnie: dachy pojazdów z detekcji pełnoklatkowej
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

---

# Przewodnik po kodzie – jak się tego nauczyć

Ten rozdział jest dla osób, które chcą **zrozumieć** kod, a nie tylko go uruchomić.
Czytaj po kolei; przy każdym kroku otwórz podany plik w PyCharm (Ctrl/Cmd + klik w nazwę funkcji
przenosi do jej definicji).

## 1. Mapa projektu w 30 sekund

```
config.yaml              ← WSZYSTKIE liczby i ustawienia (progi, czasy, ścieżki modeli)
src/
  types.py               ← „słownik” projektu: Box (ramka), BeaconCandidate, FrameResult
  config.py              ← wczytanie config.yaml, sekundy → klatki, px()
  api.py                 ← EmergencyVerifier (mózg: 1 klatka → wynik), OutputWriter (zapis)
  interface/             ← styk z częścią A: BeaconSource + atrapa (mock_beacon.py)
  tracking/tracker.py    ← „to ta sama plama co klatkę temu” (track_id)
  fusion/                ← logika decyzji: klasyfikator cech, kaskada, dopasowanie, histereza
  inference/             ← sieci neuronowe YOLO przez OpenVINO
  pipeline/              ← film: dekodowanie, pętla po klatkach, rysowanie, podgląd, maska
  data/, train/          ← przygotowanie danych i trening (wymaga requirements-train.txt)
  eval/kpi.py            ← wyniki: czas do alarmu, F1, fałszywe alarmy
app/                     ← frontend w przeglądarce (Streamlit)
scripts/                 ← narzędzia uruchamiane ręcznie (check_env, benchmark, audyt…)
tests/                   ← testy (python -m pytest -q) – świetne przykłady użycia kodu
```

## 2. Droga jednej klatki przez kod

To jest najważniejsza część – jak zrozumiesz ten przepływ, zrozumiesz projekt.

```
 MP4 ──► VideoReader ──► BeaconSource (część A) ──► EmergencyVerifier.process() ──► OutputWriter
          (klatka)          (migające plamy)          (decyzja: alarm? gdzie?)        (wideo, JSONL)
```

| # | Co się dzieje | Gdzie w kodzie |
|---|---|---|
| 1 | Pętla po klatkach filmu | [`process_video()`](src/pipeline/run_video.py#L46) |
| 2 | Dekodowanie klatki (w osobnym wątku), zmniejszenie 4K → 1080p | [`VideoReader`](src/pipeline/video_io.py#L183), [`PyAvDecoder.frames()`](src/pipeline/video_io.py#L93) |
| 3 | Część A szuka migających plam → lista `BeaconCandidate` | [`MockBeaconSource.get_candidates()`](src/interface/mock_beacon.py#L86) (atrapa) |
| 4 | Nasz „mózg” dostaje klatkę i kandydatów | [`EmergencyVerifier.process()`](src/api.py#L84) |
| 5 | Odrzucamy plamy w masce (OSD z datą, maska auta) | [`StaticMask`](src/pipeline/static_mask.py#L26) |
| 6 | Każda plama dostaje numer toru (track_id) | [`IoUTracker.update()`](src/tracking/tracker.py#L40) |
| 7 | Ocena cech: NO / UNSURE / YES | [`FeatureClassifier.score()`](src/fusion/feature_classifier.py#L104), [`Thresholds.zone()`](src/fusion/feature_classifier.py#L29) |
| 8 | Tylko UNSURE i YES: sieć YOLO na **wycinku** wokół plamy | [`run_cascade()`](src/fusion/cascade.py#L120) → [`RoiVerifier`](src/inference/roi_verifier.py#L37) → [`VehicleDetector.detect_rois()`](src/inference/vehicle_detector.py#L161) |
| 9 | Decyzja dla jednej plamy (czytaj komentarze!) | [`decide()`](src/fusion/cascade.py#L63) |
| 10 | Wygładzanie w czasie (alarm nie miga razem z kogutem) | [`TemporalFilter.update()`](src/fusion/temporal.py#L37) |
| 11 | Kilka świateł jednego koguta → jeden pojazd | [`group_into_vehicles()`](src/fusion/temporal.py#L73) |
| 12 | Wynik klatki (format z regulaminu) | [`FrameResult.to_dict()`](src/types.py) |
| 13 | Rysowanie ramek i FPS, zapis wideo i JSONL | [`OutputWriter.write()`](src/api.py#L173), [`annotate()`](src/pipeline/draw.py#L80) |

**Dlaczego tak?** Sieć neuronowa jest najwolniejsza. Kaskada uruchamia ją **tylko wtedy, gdy
coś miga i nie wiadomo, co to jest**. Gdy nic nie miga – klatka przechodzi prawie za darmo.
Dlatego mamy kilkaset FPS na CPU.

## 3. Pojęcia, które musisz znać

| Pojęcie | Co to znaczy | Gdzie |
|---|---|---|
| **Box** | Prostokąt w pikselach `[x_min, y_min, x_max, y_max]`. Ma metody: `iou()`, `expand()`, `union()`… | `src/types.py` |
| **IoU** | „Jak bardzo dwie ramki się pokrywają” (0 = wcale, 1 = identyczne). Tracker łączy ramki o dużym IoU. | `Box.iou()` |
| **Kandydat** | Migająca plama znaleziona przez część A (z cechami: kolor, częstotliwość…). | `BeaconCandidate` |
| **Track / tor** | Ta sama plama śledzona przez wiele klatek – ma stały `track_id`. | `tracker.py` |
| **Strefy NO / UNSURE / YES** | Wynik klasyfikatora cech: `score < low` → NO, `score ≥ high` → YES, pomiędzy → UNSURE. | `feature_classifier.py` |
| **Role klas** | Kod nie zna numerów klas, tylko role: `vehicle` (pojazd), `lightbar` (kogut), `suppress` (np. sygnalizator – wygasza). | `config.yaml` → `classes.roles` |
| **ROI / wycinek** | Fragment klatki wokół plamy (rozszerzony w dół, bo tam jest pojazd). Sieć patrzy tylko tam. | `roi_around()` w `vehicle_detector.py` |
| **Histereza** | Alarm włącza się po `on_delay_s`, wyłącza dopiero po `off_delay_s` bez potwierdzeń – kogut ma przerwy w miganiu. | `temporal.py` |
| **Sekundy → klatki** | W configu wszystko w sekundach; `seconds_to_frames(0.1, 30) = 3` klatki. Działa dla każdego FPS. | `config.py` |
| **px()** | Progi w pikselach są podane dla 1080p i przeliczane na wysokość klatki (360p, 720p…). | `config.py` |
| **Rozdzielczość robocza** | Film 4K liczymy w 1080p (szybciej), a ramki w JSONL przeliczamy z powrotem na 4K. | `video_io.py`, `FrameResult.scale` |
| **OpenVINO** | Biblioteka Intela do uruchamiania sieci na CPU/GPU/NPU. Model = pliki `.xml` + `.bin`. | `vehicle_detector.py` |
| **Letterbox** | Zmniejszenie obrazu z zachowaniem proporcji + szare pasy, żeby był kwadratem dla sieci. | `yolo_postprocess.py` |
| **Inferencja asynchroniczna** | Wysyłamy kilka wycinków do sieci naraz i czekamy na wszystkie – szybciej niż po kolei. | `YoloModel.submit()` / `collect()` |

## 4. W jakiej kolejności czytać pliki (ok. 2–3 godziny)

1. **`config.yaml`** (15 min) – przeczytaj komentarze. Każda liczba w projekcie jest tutaj.
2. **`src/types.py`** (15 min) – uruchom: `python -m src.types`.
3. **`tests/test_types.py`, `tests/test_cascade.py`** (20 min) – testy pokazują, jak używać kodu na małych przykładach.
4. **`src/fusion/cascade.py` → `decide()`** (20 min) – serce logiki; każda strefa ma komentarz.
5. **`src/fusion/match.py`, `temporal.py`** (20 min) – dopasowanie do pojazdu i wygładzanie.
6. **`src/api.py`** (20 min) – jak to wszystko składa się w `process()`.
7. **`src/pipeline/run_video.py`** (15 min) – pętla po klatkach, tryby benchmark/live/replay.
8. **`src/interface/mock_beacon.py`** (20 min) – jak może działać część A (atrapa).
9. Na końcu (opcjonalnie): `inference/` (sieci), `video_io.py` (wideo), `app/` (frontend).

## 5. Ćwiczenia (najlepsza nauka = zmień coś i zobacz efekt)

Za każdym razem uruchom film syntetyczny i porównaj wynik (`Gotowe: … klatki z alarmem: …`):

```bash
python scripts/make_synthetic_video.py          # raz: film z kogutem w 2–5 s i kierunkowskazem
python -m src.pipeline.run_video videos/synthetic.mp4 --mode live
```

1. **Opóźnienie alarmu.** Uruchom z `--set temporal.on_delay_s=0.5`. Alarm pojawi się później
   (u nas: 2,33 s → 2,77 s). Sprawdź w `outputs/<przebieg>/frames.jsonl`, od którego `timestamp_s`
   jest `"emergency_active": true`.
2. **Gaszenie alarmu.** `--set temporal.off_delay_s=0.1` – alarm zgaśnie prawie od razu po wyłączeniu
   koguta (porównaj ostatni `timestamp_s` z alarmem: domyślnie ok. 1 s po końcu migania).
   Zagadka: dlaczego alarm mimo to **nie miga** w przerwach między błyskami? (Podpowiedź: dwa światła
   koguta migają naprzemiennie, a pojazd ma alarm, gdy aktywny jest którykolwiek tor –
   `group_into_vehicles()` i `TemporalFilter._expire()`.)
3. **Wyłącz reguły cech.** Uruchom z `--set 'feature_classifier.rules=[]'`. Pojawi się fałszywy alarm
   na pomarańczowym kierunkowskazie na dole kadru – już od 1,7 s, zanim kogut w ogóle zacznie migać.
   To pokazuje, po co jest reguła `kierunkowskaz` w `config.yaml`.
4. **Debugowanie w PyCharm.** Postaw breakpoint (kliknij przy numerze linii) w `decide()` w
   `src/fusion/cascade.py`, uruchom `run_video.py` w trybie Debug (konfiguracja z parametrem
   `videos/synthetic.mp4`) i podejrzyj zmienne `cand`, `score`, `zone`, `detections`.
5. **Napisz test.** Skopiuj `test_unsure_alarm_only_with_vehicle` w `tests/test_cascade.py`,
   zmień score kandydata na `0.25` i sprawdź, że alarmu nie ma (strefa NO). Uruchom:
   `python -m pytest -q tests/test_cascade.py`.
6. **Frontend.** `streamlit run app/streamlit_app.py`, zmieniaj progi w panelu bocznym
   i porównuj lejek kaskady – ile kandydatów odpada na każdym etapie.

## 6. Jak czytać nieznany kod (ogólne wskazówki)

- **Zacznij od testów** – pokazują wejście i oczekiwane wyjście funkcji w kilku linijkach.
- **Każdy moduł da się uruchomić osobno**: `python -m src.tracking.tracker`, `python -m src.types`…
- **Docstring na górze pliku** mówi, po co plik istnieje; docstring funkcji – co robi i dlaczego.
- **Liczby są w `config.yaml`** – jeśli w kodzie widzisz `params["..."]`, szukaj tej nazwy w configu.
- **Cmd/Ctrl + klik** przenosi do definicji, **Alt/Option + F7** pokazuje, kto używa danej funkcji.
- Nie wiesz, co jest w zmiennej? Breakpoint + Debug zamiast `print`.
