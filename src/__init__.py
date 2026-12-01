# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Plik __init__.py mówi Pythonowi: „folder src/ to paczka kodu – można z niej
# importować” (np. „from src.detect import process_video”). Uruchamia się raz,
# zanim jakikolwiek plik z src/ zostanie użyty.
# =============================================================================

import os                                # dostęp do ustawień systemu operacyjnego

# Wyłączamy wysyłanie statystyk użycia przez OpenVINO (telemetrię) – program ma
# działać całkowicie OFFLINE, bez łączenia się z internetem.
# Musi to być ustawione, ZANIM ktokolwiek zaimportuje openvino – dlatego jest tutaj.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
