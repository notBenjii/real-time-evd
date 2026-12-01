# Benchmarki (stan: 2026-12-01)

Sprzęt pomiarowy: **Intel Core Ultra 7 155H** (Meteor Lake, ta sama rodzina co laptop demo –
Core Ultra 7 165U), iGPU **Intel Arc**, Windows 11, zasilanie sieciowe, plan „zrównoważony”,
OpenVINO 2026.5. Model: **tymczasowy YOLO11n z COCO** (powtórzyć po podmianie na nasz model).
NPU („Intel AI Boost”) jest w systemie, ale sterownik 32.0.100.2820 (08.2024) jest za stary dla
OpenVINO 2026.5 – NPU niewidoczne, nie mierzone. Szum pomiarów: ok. ±10%.

Odtworzenie:
```bash
python scripts/quantize_int8.py models/yolo11n_coco_openvino/yolo11n.xml   # INT8 (NNCF, kalibracja na videos/)
python scripts/benchmark_devices.py --devices CPU GPU.0 --iterations 300   # sama sieć
python scripts/benchmark_pipeline.py videos/synthetic_1080p.mp4 --gpu GPU.0 --repeats 5 [--no-video]
```

## 1. Sama sieć (`benchmark_devices.py`, inferencja synchroniczna, LATENCY)

| wejście | CPU FP16 | CPU INT8 | iGPU FP16 | iGPU INT8 |
|---|---|---|---|---|
| 640 (pełna klatka) | ~55 FPS (18 ms) | ~61 FPS (16 ms) | 191 FPS (5.2 ms) | 207 FPS (4.8 ms) |
| 320 (wycinek ROI) | ~120 FPS (8 ms) | ~235 FPS (4.3 ms) | 436 FPS (2.3 ms) | 511 FPS (2.0 ms) |

- iGPU jest 3–4x szybsze od CPU dla pełnej klatki.
- INT8 na CPU: ~+15% dla 640, ~+90% dla 320; na iGPU ~+10–15%.
- **Dokładność INT8 nie jest jeszcze zweryfikowana**: kalibracja była na samym syntetycznym
  filmie; na `bus.jpg` te same obiekty, ale pewności niższe (autobus 0.94 -> 0.86, osoby
  0.83–0.90 -> 0.63–0.74). Skalibrować ponownie na prawdziwych nagraniach i sprawdzić F1
  (`scripts/eval_video.py`) przed użyciem INT8 na demo.

## 2. Cały pipeline (`benchmark_pipeline.py`, Pre-AI, 1080p, 540 klatek)

FPS = od dekodowania do zapisu klatki (definicja z regulaminu); mediana z 5 (bez wideo)
albo 3 (z wideo) przebiegów. Film: `synthetic.mp4` przeskalowany do 1920x1080.

| wariant | bez zapisu wideo | z zapisem wideo (h264_qsv) |
|---|---|---|
| bez ścieżki „pojazd najpierw” | 213 | 62 |
| CPU, pełna klatka synchronicznie | 141 | 52 |
| CPU, pełna klatka async | 171 | 36* |
| CPU, INT8 | 192 | 51 |
| pełna klatka na iGPU (`device_full`) | 201 | 48 |
| **pełna klatka na iGPU + INT8** | **214** | 42* |
| wszystko na iGPU | 211 | 48 |

\* duży rozrzut między przebiegami (np. `cpu` z wideo: 30–40 FPS).

## 3. Zapis wideo w osobnym wątku (A/B na tym samym `main`, z wideo, mediana z 5)

Od tej zmiany `VideoWriter` tylko wkłada klatkę do kolejki (`output.video_queue_size`),
konwersję kolorów i kodowanie (`h264_qsv`) robi wątek w tle. Pre-AI w wersji z PR #9.

| wariant | zapis synchroniczny | wątek zapisu | zmiana |
|---|---|---|---|
| bez ścieżki „pojazd najpierw” | 43.8 | 46.0 | +5% |
| pełna klatka na CPU (async) | 41.3 | 65.8 | **+59%** |
| pełna klatka na iGPU | 45.6 | 70.4 | **+54%** |

Czekanie pętli na zapis: 9–10.5 -> 0.9–1.2 ms/klatkę. Wątek kodera dzieli jednak rdzenie z resztą:
czas części A rośnie z ~4.4 do ~8 ms, dekodowania z ~0.13 do ~2.6 ms (konwersja BGR -> NV12
kosztuje ~3.8 ms/klatkę 1080p na CPU; konwersja przez OpenCV była tylko ~0.5 ms szybsza i dawała
inne kolory – odrzucona). Czas pracy wątku kodera: `stats.json -> video_encode_thread_ms_per_frame`.

## 4. Nasze modele + preset `demo` (po PR #16/#17, 1080p, bez wideo, naprzemiennie x3)

Config z PR #16: `vehicle_model` = nasz `siren_vehicle`, `lightbar_model` włączony (tylko wycinki).

| preset | FPS (3 przebiegi) | część A [ms/kl.] | YOLO na wycinkach [ms/kl.] |
|---|---|---|---|
| `cpu` (domyślny) | 105 / 107 / 112 | 6.4–6.9 | 1.4–1.5 |
| `demo` (pełna klatka + lightbar na iGPU) | 127 / 141 / 136 | 5.6–6.2 | 0.6–0.75 |

- Start (kompilacja modeli, preset `demo`): 2.3 s bez cache -> 1.2 s z `detector.cache_dir`.
- Z włączonym `lightbar_model` kogut na dachu znanego pojazdu pomija już tylko YOLO **pojazdów**
  na wycinku (lightbar liczy dalej). Na filmie syntetycznym model nie wykrywa „pojazdu”
  z prostokątów, więc tego zysku nie widać – do zmierzenia na prawdziwych nagraniach.
- Rozrzut pomiarów na tym laptopie jest duży (ten sam wariant: 68 vs 117 FPS w osobnych sesjach) –
  porównujemy tylko przebiegi naprzemienne w jednej sesji.

## 5. Z zapisem wideo: koder QSV dzieli iGPU z sieciami (1080p, naprzemiennie)

| preset | koder | FPS (runda 1 / 2) | wątek kodera [ms/kl.] |
|---|---|---|---|
| `cpu` | h264_qsv | 45.6 / 26.7* | 13.0 / 21.1 |
| `demo` | h264_qsv | 27.2 / 25.6 | 21.2 / 22.2 |
| `demo_x264` | libx264 | **44.6 / 39.5** | 12.3 / 13.9 |
| `cpu` | libx264 | 35.5 / 29.2 | 15.3 / 16.7 |

\* runda 2 – laptop już nagrzany, wszystkie warianty wolniejsze. Wcześniejsza seria x3:
`cpu` 48 / 48 / 45, `demo` 41 / 40 / 33 (oba z QSV).

- **Bez zapisu wideo** `demo` wygrywa (132 vs 105 FPS), **z zapisem** przegrywa: sprzętowy koder
  Quick Sync i sieci na iGPU czekają na siebie (wątek kodera 12.5 -> 14–22 ms/klatkę).
- Sieci na iGPU + koder programowy (`demo_x264`) albo sieci na CPU + QSV (`cpu`) – podobnie.
  Laptop demo (Core Ultra 7 165U, 15 W) ma słabsze CPU niż 155H, więc libx264 może tam przegrać –
  **wybór presetu na prezentację: z raportu `scripts/demo_check.sh` na tym laptopie**
  (mierzy cpu / demo / demo_x264 / demo_npu, z wideo i bez).
- Do sprawdzenia na laptopie: `demo_npu` (kogut na NPU) – iGPU wolne dla kodera.

## 6. Weryfikator VLM (InternVL2-1B INT4, OpenVINO GenAI)

Sam model (wycinek 448x448, odpowiedź „yes/no”): iGPU ~450 ms, CPU ~1.1 s; wczytanie na iGPU
22 s bez cache -> 1.5 s z `vlm_verifier.cache_dir`. Na 4 kaflach z walidacji treningu
(karetki z włączonymi światłami / karetka w dzień bez świateł / autobus) – 4/4 poprawnie
(kafle mają dorysowane ramki `siren_vehicle` – mogły pomóc).

Pipeline, `synthetic_night_1080p.mp4` (18 s), bez wideo, x2:

| preset | FPS | klatki z alarmem | wycofane | TTAL | FA% | recall |
|---|---|---|---|---|---|---|
| `demo` | 193–205 | 109 | 0 | 700 ms | 8.7 | 0.77 |
| `demo_vlm` | 154–158 | 37 | 72 | **700 ms** | 0.0 | 0.41 |

VLM odpowiada ~570 ms po alarmie i (słusznie) nie uznaje szarych prostokątów za pojazd – pierwszy
alarm bez opóźnienia, wycofanie po ~0.6 s. Koszt ~20% FPS (model liczy na iGPU obok sieci).
**Czy wycofuje głównie fałszywe alarmy – do sprawdzenia na oznaczonych nagraniach** (`eval_video.py`).

## Wnioski

1. **Konfiguracja na demo:** `detector.models.vehicle_model.device_full: GPU` (+ INT8 po
   weryfikacji dokładności). Ścieżka „pojazd najpierw” na iGPU kosztuje wtedy praktycznie 0 FPS
   (214 wobec 213 bez niej), a na CPU ~20–35%.
2. **Wąskim gardłem był zapis wideo**, nie sieć (9–14 ms/klatkę w głównej pętli). Po przeniesieniu
   kodowania do osobnego wątku (sekcja 3): +54–59% FPS z wideo. Dalsze rezerwy: konwersja
   kolorów na GPU (np. VA-API/QSV z wejściem BGRx) – dopiero na laptopie demo.
3. Na CPU wszystko (część A, sieć async, koder) walczy o te same rdzenie – stąd rozrzut wyników;
   odciążenie CPU (iGPU dla sieci, sprzętowy koder w osobnym wątku) stabilizuje FPS.
4. Do powtórzenia po podmianie modelu i na laptopie demo (Ubuntu, VA-API, NPU).
