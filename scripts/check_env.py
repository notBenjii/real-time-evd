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


def check_model_files() -> list[Check]:
    cfg = load_config()
    paths = {"detector.model_xml": cfg["detector"]["model_xml"]}
    if cfg["feature_classifier"]["mode"] == "model":
        paths["feature_classifier.model_xml"] = cfg["feature_classifier"]["model_xml"]
    if cfg["audio"]["enabled"]:
        paths["audio.model_xml"] = cfg["audio"]["model_xml"]
    results = []
    for key, rel in paths.items():
        xml = resolve_path(rel)
        ok = xml.exists() and xml.with_suffix(".bin").exists()
        results.append((ok, f"{key}: {rel}" + ("" if ok else " – BRAK pliku .xml/.bin")))
    return results


def check_num_classes() -> Check:
    import openvino as ov

    cfg = load_config()
    xml = resolve_path(cfg["detector"]["model_xml"])
    if not xml.exists():
        return False, "liczba klas: nie sprawdzono (brak modelu)"
    channels = ov.Core().read_model(xml).outputs[0].partial_shape[1].get_length()
    expected = cfg["classes"]["num_model_classes"]
    return channels - 4 == expected, f"liczba klas modelu: {channels - 4}, w config.yaml: {expected}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checks: list[Check] = [check_python(), check_telemetry_off()]
    checks += [check_package(p)() for p in ("openvino", "av", "cv2", "numpy", "yaml", "streamlit")]
    if checks[2][0]:
        checks += [check_devices(), *check_model_files(), check_num_classes()]
    if checks[3][0]:
        checks += [check_h264_encoder(), check_hw_decode()]
    for ok, message in checks:
        log.info("[%s] %s", " OK " if ok else "BRAK", message)
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
