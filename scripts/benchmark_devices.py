"""FPS modeli na CPU / GPU / NPU (czysta inferencja, bez pipeline'u) – tabela + JSON.

Mierzy każdy model z detector.models (oraz warianty FP16/INT8 leżące obok, np.
models/vehicle/vehicle_fp16 i vehicle_int8) w jego rozmiarach wejścia (imgsz_full, imgsz_roi).

  python scripts/benchmark_devices.py                 # wszystkie dostępne urządzenia
  python scripts/benchmark_devices.py --devices CPU GPU --iterations 200

Wynik: outputs/benchmarks/devices_<czas>.json (używa scripts/presentation_stats.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openvino as ov  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.inference.vehicle_detector import build_model  # noqa: E402

log = logging.getLogger("benchmark")


def variants(model_xml: str) -> dict[str, Path]:
    """Model z configu + rodzeństwo *_fp16 / *_int8 (jeśli istnieje)."""
    path = resolve_path(model_xml)
    found = {path.parent.name: path}
    for sibling in path.parent.parent.glob("*_*"):
        xml = sibling / path.name
        if sibling.name.endswith(("_fp16", "_int8")) and xml.exists():
            found[sibling.name] = xml
    return found


def measure(core: ov.Core, xml: Path, device: str, imgsz: int, iterations: int) -> float:
    """Średnie FPS synchronicznej inferencji (po rozgrzewce)."""
    compiled = core.compile_model(build_model(core, str(xml), imgsz), device, {"PERFORMANCE_HINT": "LATENCY"})
    request = compiled.create_infer_request()
    image = np.random.default_rng(0).integers(0, 255, (1, imgsz, imgsz, 3), np.uint8)
    for _ in range(10):
        request.infer({0: image})
    start = time.perf_counter()
    for _ in range(iterations):
        request.infer({0: image})
    return iterations / (time.perf_counter() - start)


def run(devices: list[str], iterations: int) -> list[dict]:
    core, config, rows = ov.Core(), load_config(), []
    for name, m in config["detector"]["models"].items():
        if not resolve_path(m["model_xml"]).exists():
            log.info("%s: brak %s – pomijam", name, m["model_xml"])
            continue
        for variant, xml in variants(m["model_xml"]).items():
            for imgsz in {m.get("imgsz_full"), m.get("imgsz_roi")} - {None}:
                for device in devices:
                    try:
                        fps = measure(core, xml, device, imgsz, iterations)
                    except RuntimeError as exc:
                        log.warning("%s %s %s: %s", name, variant, device, str(exc).splitlines()[0])
                        continue
                    rows.append({"model": name, "variant": variant, "imgsz": imgsz, "device": device,
                                 "fps": round(fps, 1), "ms": round(1000 / fps, 2)})
                    log.info("%-15s %-24s %4d  %-4s %8.1f FPS  %6.2f ms", name, variant, imgsz, device, fps, 1000 / fps)
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", nargs="+", default=None, help="domyślnie: wszystkie z OpenVINO")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    devices = args.devices or [d for d in ov.Core().available_devices if d.split(".")[0] in ("CPU", "GPU", "NPU")]
    rows = run(devices, args.iterations)
    out = resolve_path("outputs/benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"devices_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=2))
    log.info("Zapisano %s", path)


if __name__ == "__main__":
    main()
