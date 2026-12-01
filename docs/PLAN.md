# Plan prac – część B (stan: 2026-12-01)

Legenda: ✅ zrobione · 🔜 następne · ⏳ czeka na dane/decyzję

## Pipeline i API
- ✅ Typy, config (sekundy → klatki, `px()` względem 1080p), tracker, kaskada, histereza, confidence
- ✅ `src/api.py`: `EmergencyVerifier.process()` wołany z pętli części A, `OutputWriter`
- ✅ Detektor OpenVINO (preprocessing w modelu, async ROI, cache per track, kilka modeli naraz)
- ✅ Wideo: rozdzielczość robocza ≤ 1920x1080, JSONL w pikselach oryginału, dekodowanie w wątku,
  sprzętowe (PyAV VideoToolbox/VA-API → ffmpeg `-hwaccel` przez pipe → programowe), PTS, 10-bit, obrót
- ✅ Niski FPS: częstotliwości < FPS/2 (przy FPS < 20: < FPS/4), waga regularności, ostrzeżenie
- ✅ `check_env`, smoke test, `make_test_variants.py`
- ✅ Dashcam: maska statyczna (`src/pipeline/static_mask.py`: auto-OSD w pierwszych sekundach,
  dolny pas, prostokąty), przekazywana części A; miganie liczone dla śledzonych plam (atrapa,
  przykład dla części A); filtr LED/PWM w kaskadzie (reguły `feature_classifier.led_filter`)
- ✅ Frontend Streamlit: zakładka „Analiza” (podgląd w przeglądarce, wyniki, KPI z `src/eval/kpi.py`)
- ✅ Ewaluacja KPI: `scripts/label_intervals.py` (oznaczanie w OpenCV) → `labels/<film>.json`,
  `scripts/eval_video.py` (P/R/F1 per klatka, odsetek FA, fałszywe epizody, TTAL per przedział, FPS;
  wiersze wg kategorii i wg rozdzielczości/FPS nagrania; `eval.json` w katalogu przebiegu).
  Parsowanie etykiet w jednym miejscu (`src/eval/labels.py`, oba formaty pliku).
- 🔜 Zakładka „Oznaczanie” we frontendzie (na bazie `src/eval/labels.py`)
  Kategorie nagrań w `labels/<film>.json` → `"category"`: `positive`, `negative`,
  `hard_negative_dashcam` (LED-y, migające sygnalizatory, OSD, wycieraczki) – osobny wiersz KPI.
  Podgląd maski statycznej we frontendzie (`static_mask.png` w katalogu przebiegu).

- ✅ Część A (Pre-AI) wpięta przez adapter `src/interface/pre_ai_source.py` (domyślne źródło)
- ✅ Ścieżka „pojazd najpierw” (`src/fusion/full_frame.py`): YOLO na pełnej klatce co
  `full_frame.interval_s`, `BeaconSource.focus_rois` (atrapa: czulsze progi), pomijanie detect_roi
  dla kogutów na dachu znanego pojazdu. Do zmierzenia na prawdziwych nagraniach dziennych.
- ✅ `debug.jsonl`: powód decyzji per kandydat (strefa, reguły, źródło YOLO, alarm)
- ✅ Stabilne ramki (`src/fusion/box_smoother.py`): EMA per pojazd, ramka z YOLO ważniejsza niż
  fallback, poprawka z pełnej klatki (syntetyczny: maks. skok 43 -> 9 px, F1 bez zmian)
- ✅ Pełna klatka asynchronicznie + `device_full` (synt., Core Ultra 155H: bez ścieżki ~350 FPS,
  CPU sync ~170, CPU async ~200, iGPU async ~305) -> na laptopie demo: `device_full: GPU`
- ✅ ~~Pre-AI: `flicker_score` = 0 -> reguła `swiatlo_stopu` zeruje kogut~~ – nieaktualne po zmianach
  części A (2026-12-01): kogut ma `flicker_score` > 0 albo None, reguła na nim nie działa (debug.jsonl)
- ✅ Tryby `run_video.py --mode benchmark|live|replay` (+ `--pace realtime|max`), duży znacznik EMERGENCY

- ✅ Benchmarki (`docs/BENCHMARKS.md`): `benchmark_devices.py`, `benchmark_pipeline.py` (FPS całego
  pipeline'u w wariantach urządzeń), `quantize_int8.py` (NNCF na klatkach z nagrań). Na demo:
  `device_full: GPU`. Wąskie gardło: synchroniczne kodowanie wideo w głównej pętli.
- ✅ Kodowanie wideo w osobnym wątku z kolejką (pkt 11): +54–59% FPS z wideo (docs/BENCHMARKS.md, sekcja 3)

- ✅ CI (GitHub Actions): pytest + smoke test na każdym PR; nocny film syntetyczny
  (`make_synthetic_video.py --night`) daje alarm przy DOMYŚLNYM configu – test regresji detekcji

- ✅ `scripts/tune_thresholds.py`: siatka progów (`tuning.grid`) -> F1 / FA / TTAL / FPS, wybór przy
  ograniczeniach, `best.yaml` – czeka na oznaczone nagrania
- ✅ Klasyfikator cech (`mode: model`): `collect_features.py` (debug.jsonl + labels -> CSV, miniatury),
  `train_feature_classifier.py` (LogisticRegression -> OpenVINO IR, ocena wg filmu),
  wektor cech `src/fusion/feature_vector.py` – czeka na oznaczone nagrania

- ✅ Preset `demo` (`--preset demo` / `EVD_PRESET=demo`): sieci na iGPU, +~27% FPS; cache
  skompilowanych modeli (`detector.cache_dir`); dla kogutów na znanym pojeździe na wycinku liczy
  już tylko `lightbar_model` (bez YOLO pojazdów)

- ✅ Halucynacje `siren_vehicle` (pojazd na drodze z maską auta, ścianie, trawniku; ramka = cały wycinek)
  dawały fałszywe alarmy z ramką na pół kadru. Teraz w dzień / o zmierzchu `siren_vehicle` musi potwierdzić
  COCO (`match.confirm_*`: IoU albo częściowa widoczność, raz na epizod); w nocy (poświata stroboskopów,
  COCO nie widzi pojazdu) decyduje specjalista. 5 nagrań: usunięte 4 dzienne halucynacje, nocna karetka
  i nocny radiowóz zostają.

## Modele (DWA jednoklasowe – każde źródło ma oznaczoną tylko jedną klasę)
- ✅ Wytrenowane i w GitHub Releases (`models-2026-12-01`, `bash scripts/get_models.sh`):
  `lightbar_model` → `lightbar` (test mAP50 0,79; tylko ciasne wycinki ROI, imgsz 384),
  `vehicle_model` → `siren_vehicle` (test mAP50 0,81 na smarttraffic).
- ✅ Model kogutów + `cascade.require_lightbar`: dashcam bez koguta 40% → 8% fałszywych klatek
  (wariant B), z `on_delay_s: 0.5` → 1,7% (wariant C), kosztem późniejszego alarmu.
- ⏳ Decyzja: domyślny wariant (B / C) – po przeglądzie wyników na nagraniach z `videos/links.txt`.
- ⚠️ `vehicle_model` uczony BEZ negatywów myli zwykłe auta z uprzywilejowanymi → na razie
  domyślnie COCO. 🔜 Następny trening: z negatywami z naszych nagrań.
- Później (opcjonalnie): pseudo-etykiety brakującej klasy + audyt → wspólny model 2-klasowy.

## Dane (Mac) – kolejność
✅ Zbiory (wersje w `data/class_map.yaml`): night_vehicles v27 + pojazdy z emergency-2 (vehicle/train),
jjmxm v19 + emergency-2 siren (lightbar/train), smarttraffic v1 valid+test (vehicle/test).
`download` → `remap` (wielokąty → ramki) → `audit_dataset` → `merge --model` (holdout, `val_from: null`
dla jjmxm – przeciek klatek) → `dedup` → `check_labels --merged` → `train` → `export`.
- ⏳ Audyt `emergency2_vehicles` (7 stron w `outputs/audit/`) → `data/bad_boxes/`.
- 🔜 **Negatywy z naszych nagrań** (cel 15–20% zbioru, dużo nocnych):
  `fetch_videos.py` (`videos/links.txt`) → `label_queue.py` (`n`/`h` = bez koguta) →
  `extract_frames.py` (1 kl./s, `labels/split.yaml`: film treningowy nigdy w teście) → `retrain.sh`.
- Później: klatki z nagrań z kogutem (pseudo-etykiety naszym modelem + poprawka), augmentacje
  dashcam (`src/data/augment.py`: OSD, odbicia w szybie, krople, szerokokątne), `visual_check.py`.

## Ocena jakości (narzędzia ✅)
- `scripts/check_quality.sh` = `run_all.sh` (wszystkie filmy, warianty A/B/C) + `eval_video.py`
  (KPI oznaczonych) + `review_alarms.py` (arkusze miniatur alarmów, fałszywe alarmy na godzinę).
- `scripts/eval_part_a.py` – sama część A; `docs/PART_A_FINDINGS.md` – zadania dla części A
  (białe stroboskopy niewidoczne dla bramki, migotanie przez drzewa, kalibracja `track_prob`).
- Tryb „wyjaśnij” (`--explain`): na nagraniu każdy kandydat z werdyktem i powodem.
- `scripts/presentation_stats.py` – liczby na slajdy (modele, FPS, KPI, FA/h, lejek przed/po kaskadzie).
- ⏳ Więcej oznaczonych nagrań z kogutem (dziś 1 z kogutem, mało do strojenia progów).

## Laptop demo (Intel Core Ultra 7 165U, Ubuntu) – ⏳ nic jeszcze nie uruchomione
**`bash scripts/demo_check.sh`** – próba generalna jednym poleceniem -> `outputs/demo_check_<czas>/report.md`
(odesłać zespołowi). Z raportu wybieramy preset na prezentację: z zapisem wideo QSV i sieci na iGPU
przeszkadzają sobie (docs/BENCHMARKS.md, sekcja 5).
`setup_laptop.sh` → `get_models.sh` → `check_env.py` (GPU/NPU) → `offline_smoke_test.sh` →
`benchmark_devices.py` / `benchmark_pipeline.py` → `check_quality.sh --device GPU`.

## Później
- Strojenie progów (`tune_thresholds.py`) na większej liczbie oznaczonych nagrań
- Trening klasyfikatora cech (`mode: model`) na oznaczonych nagraniach – narzędzia gotowe
- Opcjonalnie: audio (YAMNet), DL Streamer, VLM jako weryfikator
