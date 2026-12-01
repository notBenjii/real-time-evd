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

Opcje CLI: `--device CPU|GPU|NPU|AUTO`, `--no-video` (czysty pomiar FPS), `--max-frames N`,
`--set klucz=wartość` (np. `--set temporal.on_delay_s=0.2`).

## Architektura (kaskada)

```
klatka -> BeaconSource (część A) -> tracker IoU -> klasyfikator cech: NO / UNSURE / YES
          NO      -> odrzucony (sieć się nie uruchamia)
          UNSURE  -> YOLO na wycinku pod kogutem -> alarm tylko przy pojeździe na dachu
          YES     -> alarm; YOLO daje box_2d (opcjonalne weto); brak pojazdu -> box szacowany z koguta
       -> histereza per track (on_delay_s / off_delay_s) -> grupowanie świateł w pojazdy -> JSONL
```

## Jak wywołać nas z pętli części A

Część A prowadzi pętlę (jedno dekodowanie PyAV) i woła nas na **każdej** klatce,
także z pustą listą kandydatów. Klatka idzie przez referencję i nie jest modyfikowana.

```python
import av
from src.api import EmergencyVerifier, OutputWriter
from src.config import load_config

config = load_config()
with av.open("videos/film.mp4") as container:
    stream = container.streams.video[0]
    fps = float(stream.average_rate)
    verifier = EmergencyVerifier(config, fps=fps)
    writer = OutputWriter(config, "videos/film.mp4", fps=fps)        # wideo + JSONL + stats.json
    for frame_id, av_frame in enumerate(container.decode(stream)):
        frame = av_frame.to_ndarray(format="bgr24")                   # BGR uint8, pełna rozdzielczość
        candidates = moj_filtr(frame, frame_id, av_frame.time)        # list[BeaconCandidate], ramki w pikselach
        result = verifier.process(frame, frame_id, av_frame.time, candidates)
        writer.write(frame, result)
    writer.close(verifier.stats())
```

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
