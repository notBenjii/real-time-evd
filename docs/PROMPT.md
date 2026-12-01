# Projekt: wykrywanie aktywnych pojazdów uprzywilejowanych (Intel Edge AI Challenge) – PEŁNY PROMPT

> Jeden spójny opis projektu (oryginalna specyfikacja + wszystkie aktualizacje + stan na 2026-12-01).
> Wklej w nowej sesji, żeby kontynuować pracę.

## 0. Stan i zasady pracy
- Repozytorium: ~/PycharmProjects/real-time-evd (git, gałąź main, remote origin na GitHubie),
  PyCharm na Macu (M5), interpreter .venv (Python 3.12).
- Kod, config, testy i narzędzia JUŻ ISTNIEJĄ (stan w sekcji 16). NIE buduj od nowa: przejrzyj
  kod, porównaj z tym dokumentem, wypisz rozbieżności, potem dostosowuj małymi krokami z testami.
- Atrapa części A działa wystarczająco – nie rozbudowuj jej, chyba że wymaga tego test.
- Commity: po polsku, po każdym zakończonym etapie. BEZ atrybucji („Co-Authored-By: Claude”,
  „Generated with Claude Code” itp.) w commitach i PR – autorem jest osoba z git config
  (.claude/settings.json ma wyłączoną atrybucję). Push/PR tylko na prośbę.
- Po każdym etapie: co zrobiłeś, jak to przetestować, commit.

## 1. Cel
Pipeline, który na nagraniu MP4 z kamery samochodowej dla KAŻDEJ klatki odpowiada: „czy jest
tu pojazd z WŁĄCZONYM, MIGAJĄCYM kogutem, a jeśli tak, to gdzie?”.
Pozytyw: KAŻDY pojazd z migającym światłem ostrzegawczym na dachu (karetka, policja, straż,
laweta, pług, służby drogowe; dowolny kraj i kolor: czerwony, niebieski, pomarańczowy, biały).
Wyłączony kogut = negatyw. Fałszywe alarmy do odsiania: kierunkowskazy, światła stopu,
sygnalizacja, migające sygnalizatory, latarnie, reklamy LED, odbicia słońca, OSD kamery.

## 2. Wymagania z regulaminu
- Wejście: ścieżka do MP4 (CLI).
- Wyjście 1: wideo z adnotacjami + FPS CAŁEGO pipeline'u na obrazie.
- Wyjście 2: JSONL, jedna linia na klatkę:
  {"frame_id": int, "timestamp_s": float, "emergency_active": bool,
   "vehicles": [{"confidence": 0–1, "box_2d": [x_min,y_min,x_max,y_max],
                 "lightbar_box_2d": [x_min,y_min,x_max,y_max]}]}   # pusta lista, gdy false
  Ramki w pikselach ORYGINALNEGO filmu.
- Inferencja wyłącznie lokalnie na laptopie Intel (CPU/iGPU/NPU), zero chmury.
- Bonus 0–5: cała inferencja przez OpenVINO (robimy) + DL Streamer (później).
- Stretch 0–15: lightbar_box_2d (robimy).
- Ocena: czas od pierwszego błysku do alarmu (min), FPS (max), F1 (max), odsetek fałszywych
  alarmów (min); innowacyjność architektury 35, KPI 25, jakość 10, zespół i prezentacja 10.

## 3. Sprzęt
- Prezentacja: HP EliteBook 840 G11, Core Ultra 7 165U, iGPU Intel, NPU, 30 GB RAM, Ubuntu 26.04,
  brak NVIDIA, wszystko (pipeline + frontend) OFFLINE. Internet tylko przy instalacji/danych.
- Rozwój i trening: Mac M5 (Ultralytics, device="mps"); OpenVINO na Macu tylko CPU.
- Python 3.12 w venv na obu maszynach. Na laptop kopiujemy repo + models/.

## 4. Podział zespołu i przepływ danych
- CZĘŚĆ A (koledzy, src/beacon_a/): deterministyczny filtr klasycznego CV (PyAV + OpenCV/NumPy),
  PROWADZI PĘTLĘ PO KLATKACH, odrzuca tło kaskadą early-exit, mierzy częstotliwość i spójność
  migania ŚLEDZONYCH plam (ruch kamery!), zwraca kandydatów z ROI.
- CZĘŚĆ B (my): biblioteka wołana z pętli części A (tracking, kaskada, YOLO na ROI, wygładzanie,
  wynik), zapis wyjść, ewaluacja, frontend, benchmarki, dane i trening.
- Klatka przez REFERENCJĘ w jednym procesie: bez kopii, bez zapisu na dysk, jedno dekodowanie.
- Kod maksymalnie przejrzysty dla początkujących.

## 5. Interfejs z częścią A
- src/interface/beacon_source.py: BeaconCandidate(frame_id, box: Box [piksele klatki, którą
  dostajemy], score 0–1, track_id | None, features: dict/BeaconFeatures – flicker_score,
  frequency_hz, color red/blue/amber/white/other, brightness, blob_area, duration_s; brak = None;
  dodatkowe klucze (np. crest_factor, halo_saturation) -> features.extra).
  BeaconSource.get_candidates(frame, frame_id, timestamp_s); configure(fps, static_mask); reset().
- src/api.py – GŁÓWNE wejście:
  EmergencyVerifier(config, fps, scale=...).process(frame, frame_id, timestamp_s, candidates)
  -> FrameResult; wołany na KAŻDEJ klatce, także z pustą listą (wtedy tylko histereza).
  OutputWriter(config, video_path, fps).write(frame, result) / close(verifier.stats()).
  verifier.static_mask.array – maska dla części A.
- src/pipeline/run_video.py (process_video): nasza pętla (PyAV + BeaconSource z configu, domyślnie
  atrapa) – testy, frontend, zapas. Ta sama logika co z części A.
- Manifest JSON kolegi (wymiana przez pliki) – tylko ewentualnie jako format debug/prezentacji.

## 6. Modele i klasy (domyślnie DWA modele jednoklasowe)
Każde źródło danych ma oznaczoną tylko jedną z naszych klas, więc:
- vehicle_model -> siren_vehicle: TYLKO pojazd z WIDOCZNYM kogutem/belką (pełna klatka + wycinki),
- lightbar_model -> lightbar: kogut WŁĄCZONY LUB WYŁĄCZONY (TYLKO ciasne wycinki ROI).
config.yaml -> detector.models.*: własna ścieżka, urządzenie, progi, imgsz_full/imgsz_roi, roi.
classes.roles (vehicle / lightbar / suppress) – logika zna tylko role, nigdy numery klas.
Warianty tylko w configu: wspólny model 2-klasowy; zapasowy COCO car/truck/bus + nasz lightbar
z cascade.require_lightbar: true. Później opcjonalnie: pseudo-etykiety + audyt -> model 2-klasowy.
Obecnie vehicle_model = tymczasowo COCO yolo11n (car/bus/truck, traffic_light jako suppress),
lightbar_model wyłączony do czasu treningu.

## 7. Kaskada w EmergencyVerifier.process()
Wszystkie czasy w config.yaml w SEKUNDACH (na klatki wg FPS filmu); progi przestrzenne względem
1080p (funkcja px()).
1. Maska statyczna (OSD, maska auta) – kandydaci w masce odrzucani.
2. Pusta lista -> tylko histereza.
3. Tracker IoU (track_id, gdy część A nie daje).
4. FeatureClassifier: reguły z configu (np. amber + 1–2 Hz + nisko = kierunkowskaz) -> NO/UNSURE/YES
   (progi low/high). Częstotliwości tylko < FPS/2; przy FPS < 20 tylko < FPS/4 + waga regularności
   + ostrzeżenie. Później opcjonalnie LogisticRegression -> ONNX -> OpenVINO.
5. UNSURE i YES: modele na wycinkach wokół koguta (vehicle: rozszerzony w dół; lightbar: ciasny),
   wszystkie żądania asynchronicznie, cache per track na verify_interval_s.
6. Dopasowanie: kandydat w górnych 40% ramki pojazdu (+ margines); suppress odrzuca;
   filtr LED/PWM (nisko na pojeździe / bardzo szybkie lub nieregularne miganie, brak koguta).
   UNSURE: alarm tylko przy pojeździe. YES: alarm, opcjonalne weto. Fallback: box_2d z koguta.
   confidence = wymienialna funkcja (domyślnie iloczyn + bonusy lightbar/audio).
7. Histereza per track: on_delay_s (małe!) / off_delay_s; światła jednego koguta -> jeden pojazd.
8. lightbar_box_2d = ramka z lightbar_model albo suma ramek plam z ostatnich ~0,5 s.
9. Opcjonalnie audio (YAMNet przez OpenVINO): syrena tylko obniża progi, nigdy sama nie alarmuje.
Lejek w stats.json: klatki, kandydaci w masce, strefy, YOLO, suppress, LED, alarmy, czasy etapów.

## 8. Wideo
- Klatka robocza = min(oryginał, 1920x1080), proporcje zachowane, nigdy powiększanie całej klatki;
  JSONL w pikselach oryginału, wideo wyjściowe w rozdzielczości roboczej.
- Dekodowanie PyAV w osobnym wątku (kolejka 2–4), sprzętowe (VideoToolbox/VA-API), zapas:
  systemowy ffmpeg -hwaccel przez pipe, zawsze fallback programowy; PTS, 10-bit, obrót.
- Kodowanie: koder sprzętowy z listy, fallback libx264 veryfast.
- Maska statyczna: auto-OSD w pierwszych sekundach, dolny pas (maska auta), prostokąty z configu.
- Małe filmy: min. rozmiar wycinka, mały wycinek powiększany do imgsz.

## 9. Tryby uruchomienia (run_video.py --mode)
- benchmark (domyślny): bez podglądu, oficjalny pomiar FPS; wideo + JSONL + stats.json.
- live: okno (cv2.imshow, fallback ffplay) pokazuje najnowszą gotową klatkę, nigdy nie blokuje
  pipeline'u; --pace realtime|max; spacja = pauza, q = wyjście; plik też zapisywany.
- replay: odtwarza outputs/<przebieg>/ (plan B na demo).
- stats.json: tryb, tempo, modele i urządzenia. --device dla wszystkich albo per model.

## 10. Dane (Roboflow Universe, YOLOv11) – data/class_map.yaml
- aishwarya-s/emergency_vehicles-night -> vehicle/TRAIN: AMBULANCE, Ambulance, ambulance_flashing,
  ambulance_on, ambulancias, emergency-vehicle, Firetruck-light-on, firetruck_flashing,
  firetruck_off, firetruck_on -> siren_vehicle; usuń car, rickshaw, Not Emer; Emer -> usuń
  z ostrzeżeniem, sprawdzić w audycie.
- vehicles-23wsm/emergency-vehicles-jjmxm -> lightbar/TRAIN: ambulance small beacon, firetruck flash
  beacon, firetruck small beacon, flat beacon, long beacon -> lightbar.
- aishwarya-s/emergency-2 -> lightbar/TRAIN: siren -> lightbar, reszta usuń, tylko zdjęcia z siren.
- smarttrafficsignal/emergency_vehicles_detection -> vehicle/TEST: ambulance, emergency,
  emergency-vehicles -> siren_vehicle.
- Klasa nieopisana = błąd. Przed pobraniem zapytaj o WERSJE (obecnie version: null); po pobraniu
  wypisz zdjęcia i ramki per źródło i klasa. Klucz w .env (ROBOFLOW_API_KEY), .env poza gitem.
- Negatywy 15–20% (dużo nocnych, trudne: LED-y, migające sygnalizatory, OSD) – później.
- Kolejność: download -> remap -> audit_dataset (siatki 10x10, złe ID do data/bad_boxes/) ->
  merge --model (valid -> val, źródła testowe -> test, oversampling dashcam) -> dedup (pHash,
  usuwa z test/val prawie identyczne z train) -> check_labels.
- Później: klatki z naszych filmów (1/s), wstępne etykiety modelem + poprawka; filmy treningowe
  nigdy w teście (labels/split.yaml); rank_suspicious.py do audytu.

## 11. Trening (Mac, mps) – config.yaml -> train
- python -m src.train.train --model vehicle|lightbar [--trial]: najpierw 3 epoki z pomiarem czasu;
  vehicle imgsz 640, lightbar imgsz 384 na wycinkach ROI (make_roi_dataset, ta sama geometria co
  runtime); epochs 60, batch 16, patience 15, fliplr 0.5, mosaic 1.0; od wag COCO.
- Augmentacje (do zrobienia): szerokokątne zniekształcenie, noc, rozbłyski, downscale->upscale,
  rozmycie, JPEG, sztuczny OSD, odbicia w szybie, krople deszczu.
- Ocena: mAP50 per klasa + visual_check.py (siatka predykcji). smarttraffic = „czy działa w ogóle”;
  jakość na nagraniu jury – na oznaczonych klatkach z kamer samochodowych.
- Eksport: python -m src.train.export --model ... (FP16 + INT8 NNCF) -> models/<model>/ ->
  podmiana w config -> scripts/benchmark_devices.py (CPU/GPU/NPU).

## 12. Ewaluacja
- videos/: nagrania z kogutami (dzień, noc, lawety, kilka pojazdów) i bez (kierunkowskazy, stopy,
  sygnalizacja, migające sygnalizatory); scripts/make_test_variants.py: 360p/480p/720p/4K/15 FPS.
- Oznaczanie w Streamlit: przedziały „aktywny kogut” + pierwszy błysk + kategoria (positive /
  negative / hard_negative_dashcam) -> labels/<film>.json.
- scripts/evaluate_video.py: czas do alarmu (ms), F1 klatkowe, odsetek fałszywych alarmów, FPS;
  tabela (też wg rozdzielczości/FPS i kategorii) -> outputs/. tune_thresholds.py: siatka progów.

## 13. Frontend (Streamlit, lokalnie, offline)
- Zero logiki detekcji – wywołuje process_video() (atrapa albo część A).
- „Analiza”: upload MP4 / wybór z videos/; sidebar: urządzenia per model, progi, verify_interval_s,
  on/off_delay_s, audio; pasek postępu, podgląd co N-tą klatkę, tryb benchmarku; przycisk „Otwórz
  podgląd na żywo” (tryb live w osobnym procesie); wyniki: wideo H.264, wykres emergency_active
  i confidence (z oznaczeniami), lejek, czasy etapów, KPI, ostrzeżenia, podgląd maski statycznej,
  pobieranie JSONL/wideo, wczytywanie przebiegów z outputs/.
- „Oznaczanie”: przedziały, pierwszy błysk, kategoria -> labels/.
- .streamlit/config.toml: gatherUsageStats = false, tylko localhost.

## 14. Offline, szybkość, zasady kodu
- Runtime: tylko OpenVINO Runtime + PyAV + OpenCV + NumPy (bez ultralytics, bez sklearn.predict()).
  Telemetria OpenVINO wyłączona (src/__init__.py). Żadnych pobrań w runtime – brak pliku = czytelny błąd.
- Bez zbędnych kopii klatek, inferencja asynchroniczna, JSONL buforowany.
- Małe funkcje (< 30 linii), type hints, krótkie docstringi PO POLSKU, każdy moduł uruchamialny
  (python -m src.…), logging zamiast print, ramki przez Box, czasy w sekundach, zero magicznych liczb.

## 15. Praca zespołowa
- main zawsze działa (python -m pytest -q + bash scripts/offline_smoke_test.sh).
- Gałęzie per osoba/funkcja (feat/detector, feat/frontend, feat/pre-ai…), PR z krótkim opisem.
- Część A tylko w src/beacon_a/. Duże pliki (modele, filmy, zbiory) poza gitem, skąd je wziąć – README.

## 16. Stan (2026-12-01) i dalsza kolejność
ZROBIONE: typy, config, tracker, kaskada, histereza, filtr LED/PWM, api.py, wideo (4K, hw, wątek,
PTS, obrót, 10-bit), maska statyczna, dwa modele, tryby benchmark/live/replay, check_env,
smoke test, narzędzia danych (download/remap/audit/merge/dedup/check_labels), make_roi_dataset,
train.py, export, benchmark_devices; 107 testów. Plan szczegółowy: docs/PLAN.md.
DALEJ:
1. Wersje zbiorów -> pobranie -> audyt -> merge -> próbny trening obu modeli -> pełny trening
   -> eksport -> podmiana w configu -> benchmark CPU/GPU/NPU na laptopie.
2. Frontend (Analiza, potem Oznaczanie) + evaluate_video + tune_thresholds.
3. Augmentacje dashcam, negatywy, klatki z naszych filmów.
4. presentation_stats.py (FPS CPU/GPU/NPU, KPI przed/po kaskadzie, lejek).
5. Opcjonalnie: klasyfikator cech ONNX/OpenVINO, audio, DL Streamer, VLM jako weryfikator.
