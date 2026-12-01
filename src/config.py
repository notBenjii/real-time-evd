# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Wczytuje ustawienia z pliku config.yaml i podaje ścieżki do plików projektu.
# Dzięki temu żadna liczba do strojenia (progi, rozmiary, czasy) nie jest
# „zaszyta” w kodzie – zmieniasz ją w config.yaml, bez dotykania Pythona.
#
# Kto z niego korzysta: prawie wszystkie inne pliki (detect, vehicles, aplikacja).
# =============================================================================

from pathlib import Path                 # wygodna praca ze ścieżkami do plików i folderów

import yaml                              # odczyt plików .yaml (prosty format ustawień)

# Folder główny projektu: ten plik leży w src/, więc „rodzic rodzica” to główny folder.
# __file__ = ścieżka do tego pliku; resolve() = pełna ścieżka; parent = folder wyżej.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Wczytuje config.yaml i zwraca go jako „słownik” – zestaw par nazwa → wartość,
# np. config["lights"]["min_score"] daje 0.3.
def load_config():
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Zamienia ścieżkę względną (np. "outputs") na pełną ścieżkę w folderze projektu,
# żeby program działał niezależnie od tego, z jakiego folderu go uruchomiono.
def project_path(relative):
    return PROJECT_ROOT / relative
