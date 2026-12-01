# Zasady pracy zespołu

## Gałęzie i PR
- `main` **zawsze działa**: przed scaleniem przechodzą `python -m pytest -q` i `bash scripts/offline_smoke_test.sh`.
  Sprawdza to automatycznie **CI** (GitHub Actions, `.github/workflows/tests.yml`) na każdym PR –
  nie scalamy PR z czerwonym CI. Smoke test używa nocnego filmu syntetycznego i wymaga alarmu
  przy domyślnym configu (wykrywa regresje części A i kaskady).
- Pracujemy na gałęziach per osoba/funkcja: `feat/detector`, `feat/frontend`, `feat/pre-ai`, `fix/...`.
- Scalanie tylko przez pull request z krótkim opisem: *co*, *dlaczego*, *jak przetestować*.
- Commit po każdym zakończonym kroku, opis po polsku w trybie „co zrobiono”.

## Część A (detektor migających świateł)
- Kod tylko w `src/beacon_a/`. Część A prowadzi pętlę po klatkach i woła `EmergencyVerifier.process()`
  z `src/api.py` (przykład w README, „Jak wywołać nas z pętli części A”). Reszty kodu nie ruszacie.
- Opcjonalnie ta sama logika jako `BeaconSource` (`src/beacon_a/README.md`) – wtedy działa też frontend.
- Brakujące cechy zwracajcie jako `None` – pipeline to obsługuje.

## Kod
- Małe funkcje (< 30 linii), jedna odpowiedzialność, type hints, krótkie docstringi po polsku (co i dlaczego).
- **Zero magicznych liczb** – parametry w `config.yaml`. Czasy w sekundach, ramki przez klasę `Box`.
- Kod nigdy nie zakłada numerów klas – tylko nazwy i role (`classes.roles`).
- `logging` zamiast `print`. Każdy moduł uruchamialny: `python -m src.<pakiet>.<moduł>`.
- Runtime: tylko OpenVINO + OpenCV + numpy (bez ultralytics/torch/sklearn), żadnych pobrań w trakcie działania.

## Duże pliki
- Modele, filmy, zbiory danych i wyniki są poza gitem (`.gitignore`). Ścieżki w `config.yaml`.
- Skąd je wziąć – tabela w `README.md`. Sekrety (klucz Roboflow) w `.env`, nigdy w gicie.

## Testy
```bash
source .venv/bin/activate
python -m pytest -q                      # testy jednostkowe + end-to-end
python scripts/check_env.py              # czy środowisko jest kompletne
bash scripts/offline_smoke_test.sh       # CLI na każdym urządzeniu (CPU/GPU/NPU)
```
