# real-time-evd (wersja uproszczona)

Wykrywanie **aktywnych** pojazdów uprzywilejowanych (włączony, migający kogut) na nagraniach
wideo. Intel Edge AI Challenge. Cała inferencja lokalnie przez **Intel OpenVINO**.

Ta gałąź to **uproszczona wersja do nauki** – pełna wersja zespołu (trening, zbiory danych,
ewaluacja KPI, tryby live/replay, kaskada z trzema strefami) jest na gałęzi `main`.

**Jak to działa krok po kroku: [JAK_TO_DZIALA.md](JAK_TO_DZIALA.md).**
Każdy plik `.py` i `config.yaml` ma szczegółowe komentarze po polsku.

## Uruchomienie

```bash
pip install -r requirements-runtime.txt
pip install ultralytics                          # tylko raz, do przygotowania modelu
python scripts/export_model.py yolo11n.pt        # -> models/yolo11n_coco_openvino/
python -m streamlit run app/streamlit_app.py     # http://localhost:8501
```

Bez przeglądarki: `python -m src.detect videos/film.mp4`. Testy: `python -m pytest -q`.
Film testowy: `python scripts/make_synthetic_video.py videos/synthetic.mp4`.
