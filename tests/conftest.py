"""Wspólne ustawienia testów.

Domyślny config wymaga auta pod migającą plamą (car_model + weto, bez fallbacku), a filmy
syntetyczne nie mają aut. Testy mechaniki działają więc na presecie `mechanika` (config.yaml ->
presets), czyli na starej kaskadzie. Test domyślnego zachowania: tests/test_cascade.py.
"""
import os

from src.config import PRESET_ENV

os.environ.setdefault(PRESET_ENV, "mechanika")
