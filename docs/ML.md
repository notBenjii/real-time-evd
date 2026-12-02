# Dane, trening i modele – przewodnik

Ten dokument opisuje część projektu odpowiedzialną za **uczenie maszynowe**: skąd mamy dane, jak
je przygotowujemy, jak trenujemy modele, jak je sprawdzamy, eksportujemy do OpenVINO i jak system
ich potem używa. Każde pojęcie jest wyjaśnione przy pierwszym użyciu, a słowniczek jest w sekcji 1.

Spis treści:
0. [Po co nam w ogóle modele](#0-po-co-nam-w-ogóle-modele)
1. [Słowniczek](#1-słowniczek)
2. [Dane](#2-dane)
3. [Wycinki ROI – zbiór dla modelu koguta](#3-wycinki-roi--zbiór-dla-modelu-koguta)
4. [Trening](#4-trening)
5. [Jak czytać wyniki treningu](#5-jak-czytać-wyniki-treningu)
6. [Eksport do OpenVINO (FP16, INT8)](#6-eksport-do-openvino-fp16-int8)
7. [Jak system używa modeli](#7-jak-system-używa-modeli)
8. [Ocena na filmach](#8-ocena-na-filmach)
9. [Udostępnianie modeli zespołowi](#9-udostępnianie-modeli-zespołowi)
10. [Ściąga poleceń](#10-ściąga-poleceń)
11. [Pytania jury – gotowe odpowiedzi](#11-pytania-jury--gotowe-odpowiedzi)
12. [Ograniczenia i co dalej](#12-ograniczenia-i-co-dalej)

---

## 0. Po co nam w ogóle modele

Zadanie: w filmie z kamery samochodowej wskazać pojazd uprzywilejowany z **aktywnym** kogutem.

System działa jak lejek (kaskada). Najtańsze kroki idą pierwsze i odsiewają większość klatek,
a drogie sieci neuronowe liczą tylko tam, gdzie to potrzebne:

```
klatka ──► Część A (Pre-AI, bez sieci): „tu coś miga niebiesko/czerwono”  -> plama + cechy migania
             │
             ▼
           Wycinek wokół plamy (ROI) ──► MODEL KOGUTA (lightbar, nasz)   -> „to jest kogut” + ramka
             │
pełna      ──► MODEL COCO (car_model, gotowy)                            -> ramki aut/autobusów/ciężarówek
klatka         │
             ▼
           Dopasowanie: plama + kogut leżą w górnej części auta  -> kandydat na alarm
             ▼
           Wygładzanie w czasie (alarm po potwierdzeniu, wyłączenie po przerwie)  -> JSONL + wideo
```

**Dlaczego sieci, skoro część A widzi miganie?** Miga wiele rzeczy: kierunkowskazy, światła stop,
sygnalizacja, reklamy LED, odbicia. Sieć odpowiada na pytanie, którego samo miganie nie rozstrzyga:
*czy to, co miga, wygląda jak kogut na pojeździe*. Do tego daje ramki wymagane w wyniku:
`box_2d` (pojazd) i `lightbar_box_2d` (kogut, zadanie dodatkowe za 0–15 pkt).

Mamy trzy modele:

| model | co wykrywa | gdzie liczy | skąd |
|---|---|---|---|
| `lightbar_model` | kogut / belka świetlna (włączona lub wyłączona) | **tylko wycinki** wokół migającej plamy, 384×384 | **trenowany przez nas** |
| `car_model` | auto, autobus, ciężarówka (COCO) | pełna klatka 640×640 | gotowy YOLO11n COCO |
| `vehicle_model` | pojazd uprzywilejowany (`siren_vehicle`) | pełna klatka 640×640 | **trenowany przez nas** |

Wszystkie trzy to **YOLO11n** (najmniejsza wersja YOLO11, 2,6 mln parametrów), bo działamy na
laptopie bez karty graficznej NVIDIA i liczy się czas rzeczywisty.

---

## 1. Słowniczek

| pojęcie | znaczenie |
|---|---|
| **detekcja obiektów** | sieć dostaje obraz, zwraca listę ramek: (x_min, y_min, x_max, y_max), klasa, pewność 0–1 |
| **YOLO** | „You Only Look Once”: rodzina szybkich sieci do detekcji. Jedno przejście przez sieć = wszystkie ramki |
| **YOLO11n** | wersja 11 od Ultralytics, rozmiar *n* (nano), najmniejsza i najszybsza |
| **COCO** | publiczny zbiór 118 tys. zdjęć, 80 klas (auto, osoba, …). Gotowe wagi YOLO są na nim wytrenowane |
| **wagi** | liczby wewnątrz sieci, których sieć się uczy. Plik `.pt` (PyTorch) albo `.bin` (OpenVINO) |
| **transfer learning** | start treningu od wag COCO zamiast od losowych: sieć już „umie widzieć” krawędzie i kształty, uczymy ją tylko naszej klasy. Potrzeba dużo mniej danych |
| **klasa** | kategoria obiektu, u nas `lightbar` albo `siren_vehicle` |
| **etykieta (label)** | ręcznie zaznaczona ramka na zdjęciu treningowym; plik `.txt` w formacie YOLO: `klasa x_środka y_środka szerokość wysokość` (ułamki 0–1) |
| **train / val / test** | trzy rozłączne części danych. **train**: na nich sieć się uczy. **val (walidacja)**: sprawdzamy po każdej epoce i wybieramy najlepsze wagi. **test**: sprawdzamy raz na końcu, niczego na nim nie stroimy |
| **epoka** | jedno przejście przez cały zbiór treningowy |
| **batch** | ile zdjęć sieć widzi naraz przed jedną poprawką wag (u nas 16) |
| **loss (strata)** | liczba mówiąca, jak bardzo sieć się myli; trening ją zmniejsza. `box_loss` = położenie ramek, `cls_loss` = klasa, `dfl_loss` = dokładność krawędzi ramki |
| **przeuczenie (overfitting)** | sieć zapamiętuje zdjęcia treningowe zamiast uczyć się zasady. Objaw: strata treningowa spada, a walidacyjna przestaje spadać lub rośnie |
| **early stopping** | przerwanie treningu, gdy wynik walidacji nie poprawił się od `patience` epok (u nas 15) |
| **augmentacja** | losowe zmiany zdjęć w trakcie treningu (odbicie, kolory, skala, mozaika), żeby sieć nie uczyła się na pamięć |
| **IoU** | Intersection over Union: pole wspólne dwóch ramek / pole ich sumy. 1 = identyczne, 0 = rozłączne |
| **NMS** | Non-Maximum Suppression: z kilku nakładających się ramek tego samego obiektu zostaje ta z najwyższą pewnością |
| **próg pewności (conf)** | ramki z pewnością poniżej progu odrzucamy (kogut: 0,2, pojazd: 0,25) |
| **precision (P)** | ze wszystkich wykryć – jaki ułamek jest prawdziwy. Niska = dużo fałszywych alarmów |
| **recall (R, czułość)** | ze wszystkich prawdziwych obiektów – jaki ułamek wykryliśmy. Niska = dużo przeoczeń |
| **mAP50** | średnia precyzja po wszystkich progach pewności, ramka liczona jako trafiona przy IoU ≥ 0,5. Jedna liczba 0–1 na jakość detektora |
| **mAP50-95** | to samo, ale uśrednione po progach IoU 0,5–0,95 – surowsze dla dokładności ramek |
| **ROI** | Region of Interest – wycinek obrazu, na którym liczymy sieć zamiast na całej klatce |
| **hard negatives (trudne negatywy)** | wycinki, na których system się pomylił (np. kierunkowskaz wzięty za kogut), dodane do treningu jako „tu nie ma koguta” |
| **pHash** | „odcisk” zdjęcia; podobne zdjęcia mają podobny odcisk. Służy do usuwania prawie identycznych zdjęć |
| **OpenVINO** | biblioteka Intela do uruchamiania sieci na CPU/iGPU/NPU Intela. Wymóg konkursu |
| **IR** | format modelu OpenVINO: `.xml` (budowa sieci) + `.bin` (wagi) |
| **FP16 / INT8** | precyzja wag: 16-bitowe liczby zmiennoprzecinkowe / 8-bitowe całkowite. INT8 jest mniejszy i szybszy, ale może tracić dokładność |
| **kwantyzacja (NNCF)** | zamiana FP16/FP32 na INT8; NNCF to narzędzie Intela, które robi to z kalibracją na przykładowych zdjęciach |
| **MPS** | akceleracja treningu na GPU Maca (Apple Silicon). Trening odbywa się na Macu, inferencja na laptopie Intel |

---

## 2. Dane

### 2.1 Reguła etykiet (najważniejsza zasada)

- **`lightbar`** – kogut lub belka świetlna, **włączona albo wyłączona**, to ta sama klasa.
  Czy kogut *miga*, ocenia część A (w czasie), nie sieć (na jednym zdjęciu). Sieć ma tylko
  rozpoznać kształt koguta.
- **`siren_vehicle`** – tylko pojazd z **widocznym** kogutem. Typ pojazdu (karetka, straż,
  policja) nie ma znaczenia.

### 2.2 Źródła

Wszystkie opisane są w [`data/class_map.yaml`](../data/class_map.yaml), z wersją zbioru, mapowaniem
klas i podziałem. Zbiory publiczne pochodzą z **Roboflow Universe** (format YOLO).

| źródło | wersja | dla modelu | do czego | uwagi |
|---|---|---|---|---|
| `emergency_vehicles-night` (aishwarya-s) | v27 | pojazd | train | noc; v28 to te same zdjęcia ×3, więc bierzemy v27 |
| `emergency-vehicles-jjmxm` (vehicles-23wsm) | v19 | kogut | train | 5 typów kogutów → jedna klasa `lightbar`; valid/test to klatki z tych samych nagrań co train (82 z 98 prawie identycznych), więc **wszystko do train** |
| `emergency-2` (aishwarya-s), klasa `siren` | v1 | kogut | train + val/test | tylko zdjęcia z ≥ 1 kogutem; 15% → val, 10% → test |
| `emergency-2`, klasy pojazdów | v1 | pojazd | train + val | te same pobrane dane, inne mapowanie; tylko pojazdy z widocznym kogutem |
| `emergency_vehicles_detection` (smarttrafficsignal) | v1 | pojazd | **tylko test** | bierzemy tylko valid+test (train ma obroty o 90°) – „czy model działa w ogóle” |
| **klatki z naszych filmów bez koguta** | – | oba | train | negatywy (patrz 2.6) |
| **koguty z naszych filmów** | – | kogut | train + val | wycinki z oznaczonych odcinków (patrz 2.7) |
| **trudne negatywy** | – | kogut | train | 923 wycinki z fałszywych alarmów (patrz 2.6) |

Klucz Roboflow jest w pliku `.env` (`ROBOFLOW_API_KEY`), który **nigdy** nie trafia do gita.

### 2.3 Dlaczego dwa modele jednoklasowe, a nie jeden dwuklasowy

Każde źródło ma oznaczoną **tylko jedną** z naszych klas: jedno same koguty, inne same pojazdy.
Gdybyśmy złączyli je w jeden model z dwiema klasami, na zdjęciach „od kogutów” pojazdy byłyby
nieoznaczone. Sieć uczyłaby się wtedy, że **pojazd to tło**, i odwrotnie. Dwa osobne modele
nie mają tego problemu, a do tego model koguta może pracować na małych wycinkach (sekcja 3).

### 2.4 Mapowanie klas (remap)

Każde źródło nazywa klasy po swojemu: `ambulance_flashing`, `Firetruck-light-on`, `long beacon`…
[`src/data/remap.py`](../src/data/remap.py) zamienia je na nasze według `class_map.yaml`:
- `map`: klasa źródłowa → nasza klasa,
- `drop`: usuń ramkę (obiekt zostaje na zdjęciu jako tło – np. zwykłe auto),
- `keep_only_images_with`: zostaw tylko zdjęcia z daną klasą,
- **klasa nieopisana = błąd** – nic nie przechodzi „po cichu”.

### 2.5 Łączenie, duplikaty, audyt

- [`src/data/merge.py`](../src/data/merge.py) skleja źródła w jeden zbiór na model.
  **Oversampling**: zdjęcia z kamer samochodowych (`dashcam`) powtarzamy ×3, z internetu ×1 –
  bo nasz cel to właśnie nagrania z kamery samochodowej.
- [`scripts/dedup.py`](../scripts/dedup.py) usuwa prawie identyczne zdjęcia (pHash, odległość ≤ 6),
  szczególnie **między train a val/test** – inaczej walidacja sprawdzałaby zdjęcia, które sieć już
  widziała, i wynik byłby zawyżony.
- [`scripts/audit_dataset.py`](../scripts/audit_dataset.py) i [`scripts/check_labels.py`](../scripts/check_labels.py):
  przegląd ramek (np. „pojazd bez widocznego koguta” → do usunięcia) i kontrola formatu etykiet.

### 2.6 Negatywy i trudne negatywy

Zbiory z internetu to głównie ładne zdjęcia karetek. Nagrania z kamery samochodowej w nocy są
pełne świateł, których sieć wcześniej nie widziała. Dlatego:
- **negatywy z naszych filmów** ([`scripts/extract_frames.py`](../scripts/extract_frames.py)):
  klatki z oznaczonych filmów bez koguta, cel 15–20% zbioru,
- **trudne negatywy** ([`scripts/mine_negatives.py`](../scripts/mine_negatives.py),
  `bash scripts/hard_negatives.sh`): uruchamiamy system na filmach bez koguta, bierzemy dokładnie
  te wycinki, na których zaalarmował, **przeglądamy ręcznie** (usuwamy przypadkowe prawdziwe
  koguty) i dokładamy do treningu jako „tu nie ma koguta”. Obecnie 923 wycinki.

### 2.7 Koguty z naszych filmów

[`scripts/mine_positives.py`](../scripts/mine_positives.py) wycina koguty z odcinków, które
oznaczyliśmy jako „kogut aktywny” (`labels/<film>.json`). Wycinki co ≥ 1 s (bez 30 prawie
identycznych klatek tego samego wozu), z ręcznym przeglądem. Obecnie **394 do train, 93 do val**,
powielane ×2 w treningu (`video_positives_repeat`), bo wobec ~7,5 tys. wycinków z Roboflow
inaczej by „utonęły”.

### 2.8 Podział filmów: trening a test

Plik [`labels/split.yaml`](../labels/split.yaml): **długie** filmy idą do treningu (dużo materiału),
**krótkie** do testu. Żaden film nie jest naraz w treningu i w teście. Film `8Zyuo4PMsFg` (Paryż)
nigdy nie trafia do treningu – jest **walidacją** dla modelu koguta, czyli wagi wybieramy
między innymi po tym, jak model radzi sobie na nagraniu, którego nie widział.

### 2.9 Ile mamy danych

| zbiór | train | val | test |
|---|---|---|---|
| `datasets/lightbar_roi` (wycinki dla modelu koguta) | 8 370 | 676 (+ 93 z naszych filmów) | 402 |
| `datasets/vehicle` (pełne zdjęcia dla modelu pojazdu) | 560 | 58 | 400 |

Katalog `datasets/` jest poza gitem (za duży). Odtwarza się go poleceniami z sekcji 10.

---

## 3. Wycinki ROI – zbiór dla modelu koguta

**Problem:** kogut na klatce 1920×1080 z kamery samochodowej to często 20×10 pikseli. Gdyby sieć
dostała całą klatkę zmniejszoną do 640×640, kogut zostałby rozmyty do kilku pikseli.

**Rozwiązanie:** część A i tak mówi nam, *gdzie* coś miga. Wycinamy więc obszar wokół migającej
plamy (plama ×1,5 w każdą stronę, minimum 6% klatki) i powiększamy go do **384×384**. Kogut zajmuje
wtedy dużą część obrazu, a sieć liczy ~3× mniej pikseli niż na pełnej klatce.

**Skutek dla treningu:** sieć musi uczyć się na **takich samych wycinkach**, jakie zobaczy w
działaniu. [`src/data/make_roi_dataset.py`](../src/data/make_roi_dataset.py) robi je z pełnych
zdjęć (`config.yaml → train.lightbar.roi_dataset`):
- 3 wycinki na każdy kogut (`crops_per_box`),
- „plama” = fragment koguta o szerokości 30–100% koguta (`blob_scale`), bo część A często widzi
  tylko jedną migającą lampę, nie całą belkę,
- losowe przesunięcie plamy do 30% (`shift_frac`), bo plama nie zawsze jest w środku koguta,
- 1 wycinek tła na zdjęcie (`negatives_per_image`),
- ramka koguta zostaje w wycinku, jeśli widać ≥ 40% jej pola (`min_visible`),
- stały `seed: 0`, więc zbiór jest powtarzalny.

To ta sama zasada co w systemie: **trenuj na tym, co zobaczysz w działaniu**.

---

## 4. Trening

### 4.1 Co i jak

[`src/train/train.py`](../src/train/train.py) wywołuje trening Ultralytics z parametrami z
`config.yaml → train`. Trening odbywa się **na Macu** (`device: mps`), inferencja na laptopie Intel.

| parametr | kogut | pojazd | po co |
|---|---|---|---|
| start (wagi) | `yolo11n.pt` (COCO) | nasze poprzednie `best.pt` (dotrenowanie) | transfer learning |
| `imgsz` | 384 | 640 | rozmiar wejścia = taki jak w działaniu |
| `epochs` | 60 (maks.) | 60 (maks.) | górny limit |
| `patience` | 15 | 15 | early stopping |
| `batch` | 16 | 16 | |
| optymalizator, `lr0` | auto, 0,01 | auto, 0,01 | domyślne Ultralytics |

### 4.2 Augmentacje (zmiany zdjęć w trakcie treningu)

| augmentacja | wartość | co robi i po co |
|---|---|---|
| `fliplr` | 0,5 | odbicie lustrzane w poziomie w 50% przypadków – kogut po lewej i po prawej to ten sam kogut |
| `mosaic` | 1,0 | sklejanie 4 zdjęć w jedno – małe obiekty i różne tła; wyłączane na ostatnie 10 epok (`close_mosaic`) |
| `hsv_h/s/v` | 0,015 / 0,7 / 0,4 | zmiana odcienia (mała – kolor koguta ma znaczenie), nasycenia i jasności (duża – noc/dzień) |
| `scale` | 0,5 | powiększenie/pomniejszenie ±50% |
| `translate` | 0,1 | przesunięcie do 10% |
| `degrees` | 0 | **bez obrotów** – kamera samochodowa jest pozioma, obrócone auta nie występują |

### 4.3 Jak pilnujemy, żeby sieć nie uczyła się na pamięć

1. **Rozłączne zbiory**: dedup między train a val/test, podział filmów w `labels/split.yaml`,
   cały film walidacyjny (`8Zyuo4PMsFg`) nigdy w treningu.
2. **Early stopping**: po 15 epokach bez poprawy na walidacji trening się kończy, a zapisywane są
   wagi z **najlepszej** epoki (`best.pt`), nie z ostatniej (`last.pt`).
3. **Augmentacje**: sieć nigdy nie widzi dwa razy dokładnie tego samego obrazu.
4. **Kontrola po treningu** (krok `overfit` w `train_ai.sh`): porównanie straty walidacyjnej
   i treningowej – jeśli walidacja jest > 1,5× gorsza, wypisuje ostrzeżenie o przeuczeniu.
5. **Test na filmach**, których żaden model nie widział (sekcja 8) – ostateczny sprawdzian.

### 4.4 Uruchomienie

```bash
bash scripts/train_ai.sh                 # model koguta: dane -> trening -> eksport -> kontrola -> test
bash scripts/train_ai.sh --from test     # od wybranego kroku: apply | data | train | export | overfit | test
bash scripts/retrain.sh vehicle          # ponowny trening modelu pojazdu (albo: lightbar, all)
bash scripts/retrain.sh all --finetune   # dotrenowanie od naszych ostatnich wag (szybciej)
```
Podczas treningu otwierają się okna z paskiem epok i czasem do końca
([`scripts/train_progress.py`](../scripts/train_progress.py)) oraz z podglądem, co model widzi po
każdej epoce ([`scripts/train_preview.py`](../scripts/train_preview.py)).

Wyniki treningu: `runs/<model>/<data-czas>/` (`weights/best.pt`, `results.csv`, `results.png`,
macierz pomyłek, krzywe P/R, przykładowe predykcje).

---

## 5. Jak czytać wyniki treningu

### 5.1 Nasze ostatnie treningi

| model | przebieg | epoki | najlepsza | mAP50 | P | R | czas |
|---|---|---|---|---|---|---|---|
| kogut (`lightbar`) | `runs/lightbar/20261202-002554` | 46 (early stop) | 31 | **0,897** | 0,896 | 0,829 | ~102 s/epokę na M5 |
| pojazd (`siren_vehicle`) | `runs/vehicle/20261201-184136` | 17 (dotrenowanie) | 16 | **0,889** | 0,919 | 0,822 | – |

Jak to czytać na przykładzie koguta:
- **P = 0,896**: z 100 ramek „to kogut” ok. 90 to naprawdę koguty, 10 to pomyłki.
- **R = 0,829**: z 100 prawdziwych kogutów w walidacji model znalazł ok. 83.
- **mAP50 = 0,897**: ogólna jakość detektora; powyżej 0,85 to dobry wynik dla jednej klasy.
- **46 epok, najlepsza 31**: przez 15 epok po 31. walidacja się nie poprawiła, więc trening
  przerwał się sam (early stopping) – oznaka, że model „nauczył się, co mógł” z tych danych.

### 5.2 `results.png` – na co patrzeć

- **train/box_loss, cls_loss** spadają → sieć się uczy.
- **val/box_loss, cls_loss** spadają razem z treningowymi → uczy się zasady. Jeśli treningowe
  spadają, a walidacyjne rosną → przeuczenie.
- **metrics/mAP50** rośnie i się wypłaszcza → to moment, w którym early stopping kończy trening.

### 5.3 Ważne: mAP to nie wszystko

mAP mierzy jakość na **pojedynczych zdjęciach** z walidacji. Jury ocenia **system na filmach**:
czas do alarmu, F1 po klatkach, fałszywe alarmy, FPS. Dlatego każdy nowy model sprawdzamy jeszcze
na filmach testowych (sekcja 8) i dopiero wtedy podmieniamy go w configu.

---

## 6. Eksport do OpenVINO (FP16, INT8)

Konkurs wymaga inferencji przez OpenVINO na laptopie Intel. Model z PyTorcha (`best.pt`) trzeba
przekonwertować:

```bash
python -m src.train.export --model lightbar --weights runs/lightbar/<przebieg>/weights/best.pt
# -> models/lightbar/lightbar_fp16/best.xml (+ .bin)  i  models/lightbar/lightbar_int8/best.xml
```

- **FP16** – wagi 16-bitowe, praktycznie bez straty dokładności. **Tego używamy** (`config.yaml →
  detector.models.*.model_xml`).
- **INT8** – kwantyzacja NNCF z kalibracją na zdjęciach z naszego zbioru. Mniejszy i szybszy,
  szczególnie na NPU, ale przed użyciem trzeba porównać jakość na filmach testowych
  ([`scripts/quantize_int8.py`](../scripts/quantize_int8.py), [`scripts/benchmark_devices.py`](../scripts/benchmark_devices.py)).
- W działaniu model dostaje **stały rozmiar wejścia** (384 dla koguta, 640 dla pełnej klatki),
  a skalowanie i zamianę kolorów robi OpenVINO (`PrePostProcessor`) – szybciej niż w Pythonie.
- Dekodowanie wyjścia YOLO i NMS: [`src/inference/yolo_postprocess.py`](../src/inference/yolo_postprocess.py)
  (testowalne bez modelu).

Urządzenie (CPU / GPU / NPU) wybiera się w configu albo presetem, bez ponownego eksportu.
Na laptopie pokazowym preset `demo` liczy sieci na iGPU (`bash scripts/pokaz.sh videos/film.mp4`).

---

## 7. Jak system używa modeli

Ustawienia: `config.yaml → detector.models`, role klas: `config.yaml → classes.roles`.

1. **Model koguta (`lightbar_model`)** liczy tylko na wycinkach wokół plam z części A
   (próg pewności 0,2). Jest **wymagany** do alarmu (`cascade.require_lightbar: true`): sama
   migająca plama bez wykrytego koguta nie daje alarmu. To z niego pochodzi `lightbar_box_2d`.
   Wynik dla danego toru (obiektu śledzonego między klatkami) jest ważny 0,5 s, a wynik „brak
   koguta” sprawdzamy częściej (co 0,1 s) – jeden chybiony wycinek nie blokuje alarmu.
2. **Model COCO (`car_model`)** daje ramki aut, autobusów i ciężarówek (`box_2d`). Plama i kogut
   muszą leżeć w górnych 40% ramki pojazdu (albo tuż nad nią) – kogut jest na dachu.
3. **Model pojazdu (`vehicle_model`, `siren_vehicle`)**: od 1.12 ramki pojazdu bierzemy tylko
   z COCO (`classes.roles.vehicle: [car, bus, truck]`), bo nasz model widział „pojazdy” w drzewach
   i domach (fałszywe klatki na kamerze w dzień 23% → 0%, bez straty na karetkach i wozach
   strażackich). Mechanizm na powrót specjalisty jest gotowy: jego wykrycia muszą być
   **potwierdzone** przez COCO (`match.confirm_classes`) – model ogólny, trenowany na ogromnym
   zbiorze, pilnuje specjalisty, który miał mało danych.

   **Uwaga (pomiar 2.12):** przy obecnych rolach wykrycia `siren_vehicle` nie wpływają na wynik –
   z modelem i bez niego decyzje, ramki i pewność są identyczne co do bajtu (`pd_straz`,
   `skrzyzowanie`). Model liczy się więc na marne na każdej pełnej klatce; na laptopie pokazowym
   warto go wyłączyć (`detector.models.vehicle_model.enabled: false`) – zysk FPS bez zmiany jakości.
4. **Pewność alarmu** łączy dowody wzorem *noisy-OR*: `1 − (1 − 0,9·miganie)(1 − 0,6·pojazd)(1 − 1,0·kogut)`.
   Każdy dowód podnosi pewność, a najmocniejszy jest kogut z naszego modelu.

---

## 8. Ocena na filmach

Narzędzia: oznaczanie filmów ([`scripts/label_intervals.py`](../scripts/label_intervals.py) →
`labels/<film>.json`), przebieg systemu i tabela KPI ([`scripts/eval_video.py`](../scripts/eval_video.py)).

KPI zgodne z regulaminem:
- **czas do alarmu (TTAL)** – od pierwszego błysku do pierwszej klatki z alarmem,
- **F1 po klatkach** – średnia harmoniczna P i R liczonych po klatkach filmu,
- **odsetek fałszywych alarmów (FA%)** – klatki z alarmem poza oznaczonymi odcinkami,
- **FPS** całego pipeline'u.

**Nowy model koguta wobec poprzedniego** – 10 filmów testowych, żaden nie był w treningu,
tryb powtarzalny (`train_ai.sh`, krok `test`):

| | poprzedni | nowy |
|---|---|---|
| filmy z kogutem: czułość (klatki) | 67% | **77%** |
| F1 | 0,75 | **0,82** |
| czas do alarmu (mediana) | 923 ms | **613 ms** |
| filmy bez koguta: fałszywe klatki | 11,1% | 12,8% |

Wniosek: nowy model częściej i szybciej łapie prawdziwe koguty, kosztem trochę większej liczby
fałszywych alarmów. Fałszywe alarmy zmniejszamy głównie wygładzaniem w czasie (`temporal`) i
trudnymi negatywami, nie samym progiem modelu.

---

## 9. Udostępnianie modeli zespołowi

Modele **nie są w gicie** (za duże). Publikujemy je jako **GitHub Releases** (`models-<data>`):
paczka `evd_models_<data>.zip` (OpenVINO FP16 + INT8 wszystkich modeli) i osobno
`evd_training_reports_<data>.zip` (`best.pt`, wykresy, tabele).

```bash
bash scripts/get_models.sh              # pobiera najnowsze wydanie models-* i rozpakowuje do models/
bash scripts/get_models.sh --force      # pobierz ponownie, nawet jeśli to wydanie już jest
```

Sprawdzenie, czy na dwóch komputerach jest ten sam model – suma kontrolna wag:
```bash
python -c "import hashlib;print(hashlib.md5(open('models/lightbar/lightbar_fp16/best.bin','rb').read()).hexdigest()[:12])"
```
Wydanie `models-2026-12-02`: kogut `79654340f872`, pojazd `aa6141d0475a`.

Przed publikacją z plików usuwamy prywatne ścieżki (także z wnętrza `.pt`).

---

## 10. Ściąga poleceń

| co | polecenie |
|---|---|
| informacje o zbiorze Roboflow (przed pobraniem) | `python -m src.data.download --info` |
| pobranie zbiorów | `python -m src.data.download --all` (albo `--source <nazwa>`) |
| mapowanie klas | `python -m src.data.remap` |
| złączenie zbiorów | `python -m src.data.merge --model vehicle` / `--model lightbar` |
| usunięcie duplikatów | `python scripts/dedup.py` |
| kontrola etykiet | `python scripts/check_labels.py` |
| wycinki dla modelu koguta | `python -m src.data.make_roi_dataset` |
| koguty z naszych filmów | `python scripts/mine_positives.py` |
| trudne negatywy | `bash scripts/hard_negatives.sh` |
| **cały trening koguta** | `bash scripts/train_ai.sh` |
| trening / dotrenowanie wybranego modelu | `bash scripts/retrain.sh vehicle` / `lightbar` / `all --finetune` |
| eksport do OpenVINO | `python -m src.train.export --model lightbar --weights runs/lightbar/<przebieg>/weights/best.pt` |
| jakość na filmach testowych | `bash scripts/train_ai.sh --only test` |
| prędkość na CPU/GPU/NPU | `python scripts/benchmark_devices.py` |
| pobranie modeli | `bash scripts/get_models.sh` |

Każdy skrypt ma `--help` z pełnym opisem.

---

## 11. Pytania jury – gotowe odpowiedzi

**Dlaczego YOLO11n, a nie większy model?** Laptop bez NVIDII, wymóg czasu rzeczywistego. YOLO11n
liczy na iGPU Intela pełną klatkę 640 w kilka ms, a wycinek 384 jeszcze szybciej. Brak dokładności
nadrabiamy architekturą: sieć liczy tylko tam, gdzie część A widzi miganie, i na powiększonym
wycinku, więc mały kogut jest dla niej duży.

**Skąd dane i ile ich jest?** Cztery publiczne zbiory z Roboflow Universe (wersje w
`data/class_map.yaml`) plus nasze: koguty wycięte z oznaczonych filmów, klatki bez koguta i trudne
negatywy z fałszywych alarmów. Model koguta: ~8,4 tys. wycinków treningowych.

**Jak uniknęliście przeuczenia?** Rozłączne zbiory (dedup pHash między train a val/test, podział
po filmach), cały film walidacyjny nigdy w treningu, early stopping z wyborem najlepszej epoki,
augmentacje, kontrola straty po treningu i test na 10 filmach, których żaden model nie widział.

**Dlaczego model koguta liczy na wycinkach?** Kogut na klatce Full HD ma kilkanaście pikseli –
po zmniejszeniu całej klatki do 640 by zniknął. Wycinek wokół migającej plamy powiększony do 384
daje sieci duży obraz koguta przy ~3× mniejszym koszcie niż pełna klatka.

**Dlaczego kogut włączony i wyłączony to ta sama klasa?** Na jednym zdjęciu nie widać migania.
Sieć rozpoznaje kształt koguta, a o tym, czy jest aktywny, decyduje część A z analizy w czasie.
Gdybyśmy rozdzielili te klasy, sieć uczyłaby się rozróżniać jasność, nie kształt.

**Dlaczego nie ufacie własnemu modelowi pojazdu?** Miał mało danych i mało negatywów, więc
widział pojazdy w drzewach i ścianach. Ramki pojazdów bierzemy z modelu COCO, trenowanego na
118 tys. zdjęć; wykrycia specjalisty muszą być przez niego potwierdzone. Fałszywe klatki na
kamerze w dzień spadły z 23% do 0%.

**FP16 czy INT8?** FP16 – praktycznie bez straty dokładności. INT8 mamy wyeksportowany
(kwantyzacja NNCF z kalibracją) jako opcję dla NPU; używamy go tylko, jeśli test na filmach
nie pokaże spadku jakości.

**Jak sprawdzacie, że nowy model jest lepszy?** Nie po samym mAP. Każdy nowy model przechodzi
przez cały system na 10 filmach testowych i porównujemy KPI ze starym (sekcja 8).

---

## 12. Ograniczenia i co dalej

- **Fałszywe alarmy w nocy** (światła miasta, reklamy, odbicia) to nadal główny słaby punkt. Kolejne
  rundy trudnych negatywów + strojenie wygładzania w czasie.
- **Ramka pojazdu** przy zasłoniętym pojeździe bywa na aucie z przodu – kogut „leży na dachu”
  dwóch aut naraz.
- **Białe stroboskopy** (np. karetki) są słabo widoczne dla części A, więc model koguta nie dostaje
  wycinka (`docs/PART_A_FINDINGS.md`).
- **Mało filmów z Polski** – YouTube blokuje masowe pobieranie; uzupełniamy partiami
  (`scripts/fetch_videos.py`).
- **INT8 na NPU** – do zmierzenia na laptopie pokazowym (jakość + FPS).
