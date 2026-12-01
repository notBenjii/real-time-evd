"""Pakiet real-time-evd (część B).

Wyłączamy telemetrię OpenVINO, zanim cokolwiek zaimportuje openvino: pipeline ma działać
OFFLINE, a telemetria wysyła dane do sieci w procesie potomnym (który przy okazji ponownie
uruchamia skrypty bez `if __name__ == "__main__"`).
"""
import os

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
