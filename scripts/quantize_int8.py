"""Kwantyzacja INT8 gotowego modelu OpenVINO IR (NNCF), kalibracja na klatkach z NAGRAŃ.

Działa na dowolnym .xml (model COCO, nasz vehicle/lightbar) bez ultralytics i bez zbioru
treningowego – kalibracja na klatkach z kamer samochodowych z `videos/` (pkt 7 specyfikacji).
Wynik ląduje obok jako katalog <katalog_modelu>_int8/ (z tą samą nazwą .xml), więc
scripts/benchmark_devices.py od razu porównuje FP16 z INT8.

  python scripts/quantize_int8.py models/yolo11n_coco_openvino/yolo11n.xml
  python scripts/quantize_int8.py models/vehicle/vehicle_fp16/best.xml --imgsz 640 --frames 300

UWAGA: dokładność INT8 sprawdź na oznaczonych nagraniach (scripts/eval_video.py) – kalibracja
na nietypowych klatkach (np. tylko syntetyczny film) może pogorszyć detekcję.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openvino as ov  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.inference.yolo_postprocess import letterbox  # noqa: E402
from src.pipeline.video_io import VideoReader  # noqa: E402

log = logging.getLogger("quantize")
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi")


def calibration_frames(videos: list[Path], imgsz: int, count: int, video_cfg: dict) -> list[np.ndarray]:
    """Równomiernie rozłożone klatki ze wszystkich filmów, przeskalowane jak w runtime (letterbox)."""
    per_video = max(1, count // max(len(videos), 1))
    frames: list[np.ndarray] = []
    for video in videos:
        reader = VideoReader(video, video_cfg)
        step = max(1, (reader.info.frame_count or per_video) // per_video)
        for frame_id, _, frame in reader:
            if frame_id % step == 0 and len(frames) < count:
                frames.append(to_model_input(letterbox(frame, imgsz)[0]))
        reader.close()
    if not frames:
        raise SystemExit("Brak klatek do kalibracji – wrzuć nagrania do videos/")
    log.info("Kalibracja: %d klatek z %d filmów", len(frames), len(videos))
    return frames


def to_model_input(image_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float NCHW /255 – to, co sieć dostaje po preprocessingu runtime.

    Kwantyzujemy model BEZ doklejonego preprocessingu: runtime (build_model) dokleja go sam,
    tak jak dla FP16 – inaczej obraz byłby normalizowany dwa razy.
    """
    return (image_bgr[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32)


def quantize(xml: Path, imgsz: int, frames: list[np.ndarray]) -> Path:
    """NNCF post-training quantization surowego modelu (wejście float NCHW RGB 0–1)."""
    import nncf  # tylko tutaj – runtime nie potrzebuje NNCF

    model = ov.Core().read_model(xml)
    model.reshape({model.inputs[0].get_any_name(): [1, 3, imgsz, imgsz]})
    quantized = nncf.quantize(model, nncf.Dataset(frames), preset=nncf.QuantizationPreset.MIXED,
                              subset_size=len(frames))
    target = xml.parent.parent / f"{xml.parent.name}_int8" / xml.name
    target.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized, target, compress_to_fp16=False)
    log.info("Zapisano %s", target)
    return target


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_xml", type=Path)
    parser.add_argument("--imgsz", type=int, default=640, help="rozmiar wejścia (imgsz_full modelu)")
    parser.add_argument("--frames", type=int, default=300, help="ile klatek do kalibracji")
    parser.add_argument("--videos", type=Path, default=resolve_path(config["paths"]["videos"]))
    args = parser.parse_args()
    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    frames = calibration_frames(videos, args.imgsz, args.frames, config["video"])
    quantize(resolve_path(args.model_xml), args.imgsz, frames)


if __name__ == "__main__":
    main()
