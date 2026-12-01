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
- 🔜 Pre-AI na syntetycznym filmie: `flicker_score` (spectral_purity) = 0 -> reguła `swiatlo_stopu`
  zeruje kogut 3.75 Hz (widać w debug.jsonl) – uzgodnić z częścią A mapowanie cechy / regułę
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

## Modele (domyślnie DWA jednoklasowe – każde źródło ma oznaczoną tylko jedną klasę)
- `vehicle_model` → `siren_vehicle` (pełna klatka + wycinki), `lightbar_model` → `lightbar`
  (TYLKO ciasne wycinki ROI). Osobne ścieżki, urządzenia, progi (config: `detector.models`).
- Teraz: `vehicle_model` = tymczasowo COCO (car/bus/truck, traffic_light → suppress),
  `lightbar_model` wyłączony do czasu treningu.
- Później (opcjonalnie): pseudo-etykiety brakującej klasy + audyt → wspólny model 2-klasowy.

## Dane (Mac) – kolejność (narzędzia ✅, dane ⏳)
Źródła: night_vehicles (vehicle/train), jjmxm_beacons + emergency2_sirens (lightbar/train),
smarttraffic_test (vehicle/test). Kolejność:
`download` → `remap` → `audit_dataset` → `merge --model` → `dedup` (automatycznie w train) →
`check_labels --merged` → `train --model ... --trial` → `train` → `export --model` → `benchmark_devices`.
1. ⏳ Wersje zbiorów (`version: null` w `data/class_map.yaml`) – do ustalenia przed pobraniem.
2. Pobranie → `src.data.remap` (klasa nieopisana = błąd) → **audyt**:
   `scripts/audit_dataset.py` (siatki 10x10 miniatur z ID ramek i pytaniem kontrolnym)
   → `data/bad_boxes/<źródło>.txt` → `src.data.merge` (usuwa złe ramki / całe zdjęcia).
3. Scalanie z oversamplingiem wg domeny (`merge.oversample` w class_map: dashcam x3).
   Podział train/val WEDŁUG ŹRÓDŁA; negatywy 15–20% (dużo nocnych, trudne: migające sygnalizatory);
   `scripts/check_labels.py` (ostrzeżenie: siren_vehicle bez lightbar = nieoznaczone koguty).
4. Metadane on/off (`lightbar_state`) → testy: zgaszony kogut ⇒ `emergency_active = false`.

## Trening (Mac, `device="mps"`)
1. Próbny przebieg `epochs=3` (pomiar czasu epoki), potem `yolo11n.pt`, imgsz=640, epochs=60,
   batch=16, patience=15, fliplr=0.5, mosaic=1.0 + augmentacje (`src/data/augment.py`, z poprawnym
   przeliczaniem ramek): szerokokątne zniekształcenie, noc, rozbłyski, downscale→upscale, rozmycie,
   JPEG, **sztuczny OSD** (losowa data/godzina/prędkość w rogu), **odbicia w szybie**, **krople deszczu**.
2. Ocena: mAP50 per klasa + `scripts/visual_check.py` (siatka predykcji na val i klatkach z filmów).
3. Eksport FP16 + INT8 (NNCF) → podmiana w `models/` i `config.yaml` → benchmark CPU/GPU/NPU.
4. `scripts/extract_frames.py` (1 kl./s) → wstępne etykiety naszym modelem → poprawka → dotrenowanie.
   Filmy treningowe NIGDY w teście (`labels/split.yaml`). `scripts/rank_suspicious.py` do audytu.
5. Jeśli `detect_roi` < pełna klatka: dotrenowanie na wycinkach (`make_roi_dataset.py`).

## Później
- Strojenie progów (`tune_thresholds.py`), `benchmark_devices.py`, `presentation_stats.py`
- Opcjonalnie: klasyfikator cech ONNX/OpenVINO, audio (YAMNet), DL Streamer, VLM jako weryfikator
