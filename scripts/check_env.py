"""Raport OK/BRAK: czy środowisko jest gotowe do uruchomienia pipeline'u (offline).

Uruchom: python scripts/check_env.py
Kod wyjścia 0 = wszystko OK, 1 = czegoś brakuje.
"""
from __future__ import annotations

import importlib
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402

log = logging.getLogger("check_env")
Check = tuple[bool, str]


def check_python() -> Check:
    ok = sys.version_info[:2] == (3, 12)
    return ok, f"Python {sys.version.split()[0]} (wymagany 3.12)"


def check_package(name: str) -> Callable[[], Check]:
    def run() -> Check:
        try:
            module = importlib.import_module(name)
            return True, f"{name} {getattr(module, '__version__', '')}"
        except ImportError:
            return False, f"{name} – brak, uruchom: pip install -r requirements-runtime.txt"
    return run


def check_devices() -> Check:
    import openvino as ov

    devices = ov.Core().available_devices
    missing = [d for d in ("CPU", "GPU", "NPU") if not any(x.startswith(d) for x in devices)]
    note = f" (brak: {', '.join(missing)} – na laptopie Intel zobacz scripts/setup_laptop.sh)" if missing else ""
    return "CPU" in devices, f"urządzenia OpenVINO: {devices}{note}"


def check_telemetry_off() -> Check:
    import os

    ok = os.environ.get("OPENVINO_TELEMETRY_OPTOUT") == "1"   # ustawia src/__init__.py
    return ok, "telemetria OpenVINO wyłączona (tryb offline)" if ok else "telemetria OpenVINO WŁĄCZONA"


def check_hw_decode() -> Check:
    """Dekodowanie sprzętowe: PyAV (VA-API / VideoToolbox) albo systemowy ffmpeg -hwaccel."""
    from av.codec.hwaccel import hwdevices_available

    from src.pipeline.video_io import default_hw_device

    device, pyav = default_hw_device(), hwdevices_available()
    if device in pyav:
        return True, f"dekodowanie sprzętowe: PyAV {device}"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and device in subprocess.run([ffmpeg, "-v", "quiet", "-hwaccels"], capture_output=True,
                                           text=True).stdout:
        return True, f"dekodowanie sprzętowe: systemowy ffmpeg -hwaccel {device} (PyAV ma tylko {pyav})"
    return True, (f"dekodowanie sprzętowe NIEDOSTĘPNE ({device}) – działa programowe; na Ubuntu: "
                  f"sudo apt install ffmpeg intel-media-va-driver-non-free vainfo")


def check_h264_encoder() -> Check:
    import av

    ok = "libx264" in av.codecs_available
    return ok, "koder H.264 w PyAV: " + ("libx264" if ok else "BRAK – zainstaluj oficjalną paczkę 'av' z pip")


def check_models() -> list[Check]:
    """Każdy włączony model: pliki .xml/.bin i liczba klas zgodna z configiem."""
    import openvino as ov

    from src.config import enabled_models
    from src.inference.vehicle_detector import model_num_classes

    cfg, core, results = load_config(), ov.Core(), []
    for name, m in enabled_models(cfg).items():
        xml = resolve_path(m["model_xml"])
        if not (xml.exists() and xml.with_suffix(".bin").exists()):
            results.append((False, f"{name}: {m['model_xml']} – BRAK pliku .xml/.bin"))
            continue
        found = model_num_classes(core, m["model_xml"])
        ok = found in (None, m["num_model_classes"])
        results.append((ok, f"{name}: {m['model_xml']} na {m['device']}, klasy modelu {found}, "
                            f"w configu {m['num_model_classes']}"))
    for key in ("feature_classifier", "audio"):
        section = cfg[key]
        if section.get("mode") == "model" or section.get("enabled") is True:
            xml = resolve_path(section["model_xml"])
            results.append((xml.exists(), f"{key}: {section['model_xml']}" + ("" if xml.exists() else " – BRAK")))
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checks: list[Check] = [check_python(), check_telemetry_off()]
    checks += [check_package(p)() for p in ("openvino", "av", "cv2", "numpy", "yaml", "streamlit")]
    if checks[2][0]:
        checks += [check_devices(), *check_models()]
    if checks[3][0]:
        checks += [check_h264_encoder(), check_hw_decode()]
    for ok, message in checks:
        log.info("[%s] %s", " OK " if ok else "BRAK", message)
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
