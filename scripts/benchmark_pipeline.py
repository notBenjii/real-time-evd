"""FPS CAŁEGO pipeline'u (dekodowanie -> część A -> kaskada -> zapis) w różnych konfiguracjach.

To jest liczba z regulaminu (FPS od dekodowania do zapisu klatki), w odróżnieniu od
scripts/benchmark_devices.py, który mierzy samą sieć. Każdy wariant = nadpisania configu;
uruchamiany `--repeats` razy, w tabeli mediana FPS i średnie czasy etapów.

  python scripts/benchmark_pipeline.py videos/film.mp4
  python scripts/benchmark_pipeline.py videos/film.mp4 --variants cpu igpu_full --repeats 5
  python scripts/benchmark_pipeline.py videos/film.mp4 --gpu GPU.0 --no-video

Wynik: outputs/benchmarks/pipeline_<czas>.json i .md (tabela do prezentacji).
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.pipeline.run_video import process_video  # noqa: E402

log = logging.getLogger("benchmark_pipeline")
INT8_XML = "models/yolo11n_coco_openvino_int8/yolo11n.xml"   # nadpisz --int8-xml po podmianie modelu
VEHICLE = "detector.models.vehicle_model"


def variants(gpu: str, int8_xml: str) -> dict[str, dict[str, Any]]:
    """Warianty do porównania (nazwa -> nadpisania configu). GPU = zintegrowana grafika Intela."""
    return {
        "bez_pelnej_klatki": {"full_frame.interval_s": 0},
        "cpu_sync": {"full_frame.async_inference": False},
        "cpu": {},
        "cpu_int8": {f"{VEHICLE}.model_xml": int8_xml},
        "igpu_full": {f"{VEHICLE}.device_full": gpu},
        "igpu_full_int8": {f"{VEHICLE}.device_full": gpu, f"{VEHICLE}.model_xml": int8_xml},
        "igpu_all": {f"{VEHICLE}.device": gpu},
    }


def run_variant(video: Path, config: dict, overrides: dict, repeats: int, out: Path) -> dict[str, Any]:
    """`repeats` przebiegów jednego wariantu; mediana FPS i czasy etapów z najlepszego."""
    runs = [process_video(video, config, overrides=overrides, output_dir=out / f"run{i}").stats
            for i in range(repeats)]
    fps = [s["fps_pipeline"] for s in runs]
    best = max(runs, key=lambda s: s["fps_pipeline"])
    return {"fps_median": round(statistics.median(fps), 1), "fps_all": fps,
            "stage_ms_per_frame": best["stage_ms_per_frame"], "models": best["models"],
            "alarm_frames": best.get("funnel", {}).get("6_klatki_z_alarmem", 0)}


def to_markdown(results: dict[str, dict], meta: dict) -> str:
    """Tabela do prezentacji: wariant, FPS (mediana), najważniejsze etapy [ms/klatkę]."""
    stages = ["0a_dekodowanie", "1_beacon", "1c_yolo_pelna_klatka", "3_kaskada_z_yolo", "5c_kodowanie_wideo"]
    lines = [f"Film: `{meta['video']}` · {meta['frames']} klatek · {meta['repeats']} przebiegi · {meta['date']}", "",
             "| wariant | FPS (mediana) | " + " | ".join(stages) + " |",
             "|---|---|" + "---|" * len(stages)]
    for name, r in results.items():
        times = [str(r["stage_ms_per_frame"].get(s, "-")) for s in stages]
        lines.append(f"| {name} | {r['fps_median']} | " + " | ".join(times) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--variants", nargs="+", default=None, help="domyślnie wszystkie")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpu", default="GPU", help="nazwa iGPU w OpenVINO (np. GPU albo GPU.0)")
    parser.add_argument("--int8-xml", default=INT8_XML)
    parser.add_argument("--no-video", action="store_true", help="bez kodowania wideo (sama analiza)")
    args = parser.parse_args()
    config = load_config()
    all_variants = variants(args.gpu, args.int8_xml)
    chosen = {n: all_variants[n] for n in (args.variants or all_variants)}
    if not resolve_path(args.int8_xml).exists():
        chosen = {n: o for n, o in chosen.items() if args.int8_xml not in o.values()}
        log.info("Brak %s – pomijam warianty INT8 (scripts/quantize_int8.py)", args.int8_xml)
    out = resolve_path("outputs/benchmarks") / f"pipeline_{datetime.now():%Y%m%d-%H%M%S}"
    common = {"output.write_video": not args.no_video, "output.debug_jsonl": False}
    results = {}
    for name, overrides in chosen.items():
        results[name] = run_variant(args.video, config, {**common, **overrides}, args.repeats, out / name)
        log.info("%-18s %7.1f FPS  %s", name, results[name]["fps_median"], results[name]["fps_all"])
    frames = sum(1 for _ in (out / name / "run0" / "frames.jsonl").open(encoding="utf-8"))
    meta = {"video": str(args.video), "frames": frames, "repeats": args.repeats,
            "date": f"{datetime.now():%Y-%m-%d %H:%M}", "write_video": not args.no_video}
    (out.with_suffix(".json")).write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(results, meta), encoding="utf-8")
    print(to_markdown(results, meta))   # tabela to wynik skryptu
    log.info("Zapisano %s.json / .md", out)


if __name__ == "__main__":
    main()
