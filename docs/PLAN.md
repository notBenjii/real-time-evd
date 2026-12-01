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
- 🔜 Frontend Streamlit: zakładka „Analiza” (w tym ostrzeżenia z `stats.json["warnings"]`)
- 🔜 Zakładka „Oznaczanie” + `scripts/evaluate_video.py` (KPI, także tabela wg rozdzielczości/FPS)
  Kategorie nagrań w `labels/<film>.json` → `"category"`: `positive`, `negative`,
  `hard_negative_dashcam` (LED-y, migające sygnalizatory, OSD, wycieraczki) – osobny wiersz KPI.
  Podgląd maski statycznej we frontendzie (`static_mask.png` w katalogu przebiegu).

## Klasy modelu
- Docelowo DWIE klasy: `0 siren_vehicle` (tylko pojazd z WIDOCZNYM kogutem), `1 lightbar`
  (kogut włączony LUB wyłączony – miganie ocenia część A).
- Wariant zapasowy tylko w configu: pojazdy z COCO + `lightbar` z naszego modelu
  (`detector.extra_models`, `cascade.require_lightbar: true`).
- Teraz: tymczasowo COCO (car/bus/truck → vehicle, traffic_light → suppress).

## Dane (Mac) – kolejność
1. ⏳ `python -m src.data.download --info` (klucz w `.env`) → wersje i dokładne nazwy klas
   → uzupełnić `data/class_map.yaml` (TODO-sy, `version: null`).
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
