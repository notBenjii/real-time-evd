"""Odcisk środowiska: czy dwa komputery (np. Mac i laptop pokazowy) liczą TO SAMO.

Wypisuje: commit gita, sumy kontrolne configu i modeli, wersje bibliotek, urządzenia i dekoder,
a na końcu wynik na jednym filmie w trybie powtarzalnym (--deterministic, CPU) – ten wynik
MUSI być identyczny na obu komputerach, jeśli kod, config i modele są te same.

  python scripts/env_fingerprint.py                       # film: videos/skrzyzowanie.mp4
  python scripts/env_fingerprint.py --video videos/test.mp4 --device GPU
  python scripts/env_fingerprint.py --decode auto          # z dekoderem sprzętowym (VA-API / VideoToolbox)
Wynik wklej do porównania (albo: --out odcisk_mac.json i porównaj pliki).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import enabled_models, load_config, resolve_path  # noqa: E402


def md5(path: Path) -> str:
    if not path.exists():
        return "BRAK PLIKU"
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=resolve_path(".")).stdout.strip()
    except OSError:
        return "?"


def versions() -> dict[str, str]:
    import av
    import cv2
    import numpy
    import openvino as ov
    return {"python": platform.python_version(), "openvino": ov.__version__, "av": av.__version__,
            "opencv": cv2.__version__, "numpy": numpy.__version__,
            "system": f"{platform.system()} {platform.release()} {platform.machine()}",
            "devices": ",".join(ov.Core().available_devices)}


def models(config: dict) -> dict[str, str]:
    """Suma kontrolna .bin każdego włączonego modelu (to wagi – muszą się zgadzać co do bitu)."""
    return {name: f"{m['model_xml']} {md5(resolve_path(m['model_xml']).with_suffix('.bin'))} ({m['device']})"
            for name, m in enabled_models(config).items()}


def deterministic_run(video: str, device: str | None, decode: str) -> dict:
    """Jeden film w trybie powtarzalnym: klatki z alarmem + suma kontrolna wszystkich decyzji."""
    from src.pipeline.run_video import process_video
    out = resolve_path("outputs/fingerprint")
    cfg = load_config()
    overrides = {"output.write_video": False, "full_frame.async_inference": False, "video.decode": decode}
    if device:
        overrides.update({f"detector.models.{n}.device": device for n in cfg["detector"]["models"]})
    summary = process_video(video, cfg, overrides=overrides, output_dir=out)
    rows = [json.loads(line) for line in summary.jsonl_path.read_text().splitlines()]
    alarms = [r["frame_id"] for r in rows if r["emergency_active"]]
    return {"video": video, "frames": len(rows), "alarm_frames": len(alarms),
            "first_alarm_s": next((r["timestamp_s"] for r in rows if r["emergency_active"]), None),
            "decisions_md5": hashlib.md5(json.dumps([r["emergency_active"] for r in rows]).encode()).hexdigest()[:12],
            "decoder": summary.stats.get("decoder"), "fps": summary.stats.get("fps_pipeline")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="videos/skrzyzowanie.mp4")
    parser.add_argument("--device", default=None, help="domyślnie z configu; porównujcie najpierw na CPU")
    parser.add_argument("--decode", default="sw", choices=["sw", "auto", "hw"],
                        help="sw (domyślnie) = te same piksele na każdym komputerze; auto = sprzętowy dekoder")
    parser.add_argument("--out", type=Path, default=None, help="zapisz odcisk do pliku JSON")
    args = parser.parse_args()
    config = load_config()
    report = {"git": f"{git('rev-parse', '--abbrev-ref', 'HEAD')} @ {git('rev-parse', '--short', 'HEAD')}",
              "git_dirty": git("status", "--porcelain", "--", "src", "config.yaml") or "czysto",
              "config_md5": md5(resolve_path("config.yaml")), "models": models(config), "versions": versions(),
              "deterministic_run": deterministic_run(args.video, args.device or "CPU", args.decode)}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
