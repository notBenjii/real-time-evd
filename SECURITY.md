# Bezpieczeństwo

## Zgłaszanie podatności

Podatności zgłaszaj **prywatnie**: w zakładce *Security* tego repozytorium na GitHubie wybierz
*Report a vulnerability* (GitHub Private Vulnerability Reporting). Nie zakładaj publicznego issue.
Opisz: co, jak odtworzyć (plik, komenda, wersja z `git rev-parse HEAD`) i jaki jest skutek.
Odpowiadamy w miarę możliwości w czasie hackathonu; poprawki trafiają na `main` przez pull request.

## Wspierane wersje

Wspierana jest tylko bieżąca gałąź `main`.

## Założenia bezpieczeństwa projektu

- **Wszystko lokalnie.** Inferencja wyłącznie na laptopie (OpenVINO: CPU / GPU / NPU), zero chmury.
  Runtime nie pobiera niczego w trakcie działania (bez `ultralytics` i `torch` w
  `requirements-runtime.txt`); brak pliku modelu = czytelny błąd, nie pobranie.
- **Frontend tylko na localhost.** `.streamlit/config.toml`: `server.address = "localhost"`,
  `gatherUsageStats = false`. Nie wystawiaj aplikacji w sieci bez uwierzytelniania – pozwala wgrać
  i przetwarzać dowolne pliki.
- **Sekrety poza gitem.** Klucz Roboflow tylko w `.env` (w `.gitignore`), używany wyłącznie przy
  pobieraniu danych na Macu. Nigdy nie wpisuj kluczy do `config.yaml`, kodu ani notatników.
- **Nagrania mogą zawierać dane osobowe** (tablice rejestracyjne, twarze, lokalizacja w OSD).
  Filmy, wyniki i zbiory danych są poza gitem (`videos/`, `outputs/`, `datasets/`); nie publikuj
  ich bez zgody i anonimizacji.
- **Pliki wejściowe traktujemy jak niezaufane.** MP4 dekoduje PyAV/FFmpeg – aktualizuj `av`
  i `opencv-python`. Modele (`.xml` + `.bin`) i wagi `.pt` ładuj tylko z własnego treningu
  lub zaufanego źródła (pliki `.pt` to pickle – mogą wykonać kod przy wczytaniu).
- **Konfiguracja:** `config.yaml` czytany przez `yaml.safe_load`; wpis `beacon.source` importuje
  wskazaną klasę Pythona, więc config z nieznanego źródła traktuj jak kod.

## Zależności

Zależności są w `requirements-runtime.txt` (laptop, uruchamianie) i `requirements-train.txt`
(trening na Macu). Przed demo zaktualizuj je w świeżym venv (`scripts/setup_laptop.sh`) i uruchom
`python -m pytest -q` oraz `python scripts/check_env.py`.
