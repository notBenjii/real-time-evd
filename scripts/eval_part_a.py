"""Pomiar SAMEJ części A (Pre-AI) na oznaczonych nagraniach – bez YOLO i reszty kaskady.

Dla każdego progu pewności kandydata liczy:
  czas do 1. kandydata  – od początku migania do pierwszej klatki z kandydatem >= próg [ms]
  czułość klatek        – ułamek klatek z migającym kogutem, w których jest kandydat >= próg
  fałszywe klatki       – ułamek klatek BEZ koguta, w których jest kandydat >= próg
oraz tryb oświetlenia (light_mode), który część A przypisała nagraniu.

  python scripts/eval_part_a.py videos/skrzyzowanie.mp4 videos/nagranie2.mp4
  python scripts/eval_part_a.py videos/*.mp4 --set roi_y0=0.0 --set proc_width=960
(--set nadpisuje pola PreAIConfig jak config.yaml -> beacon_a.pre_ai_overrides; --profile cctv itp.)
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, merge_overrides, resolve_path  # noqa: E402
from src.eval.labels import find_labels, load_labels  # noqa: E402
from src.interface.pre_ai_source import PreAIBeaconSource  # noqa: E402
from src.pipeline.video_io import VideoReader  # noqa: E402

log = logging.getLogger("eval_part_a")
THRESHOLDS = (0.3, 0.5, 0.8)


def frame_scores(video: Path, config: dict) -> tuple[list[tuple[float, float]], Counter]:
    """(czas, najwyższa pewność kandydata w klatce) dla każdej klatki + liczniki trybu oświetlenia."""
    reader = VideoReader(video, config["video"])
    source = PreAIBeaconSource(config)
    source.configure(reader.info.fps, None)
    scores, modes = [], Counter()
    for frame_id, t, frame in reader:
        cands = source.get_candidates(frame, frame_id, t)
        scores.append((t, max((c.score for c in cands), default=0.0)))
        modes.update(c.features.get("light_mode") for c in cands[:1])
    reader.close()
    return scores, modes


def metrics(scores: list[tuple[float, float]], intervals: list, threshold: float) -> dict:
    """Czas do 1. kandydata, czułość i fałszywe klatki dla jednego progu."""
    inside = [(t, s) for t, s in scores if any(i.contains(t) for i in intervals)]
    outside = [(t, s) for t, s in scores if not any(i.contains(t) for i in intervals)]
    first = None
    if intervals:
        start = min(i.reference_s for i in intervals)
        first = next((t for t, s in inside if s >= threshold and t >= start), None)
        first = None if first is None else round(1000 * (first - start))
    return {"ttfc_ms": first,
            "recall": sum(s >= threshold for _, s in inside) / len(inside) if inside else None,
            "fp_rate": sum(s >= threshold for _, s in outside) / len(outside) if outside else None}


def fmt(value: float | None, percent: bool = False) -> str:
    if value is None:
        return "-"
    return f"{100 * value:5.1f}%" if percent else f"{value:6.0f}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="POLE=WARTOŚĆ", help="pole PreAIConfig")
    parser.add_argument("--profile", default=None, help="profil z beacon_a.profiles, np. cctv")
    args = parser.parse_args()
    overrides = {k: yaml.safe_load(v) for k, _, v in (s.partition("=") for s in args.set)}
    base = load_config()
    config = merge_overrides(base, {
        "beacon_a.pre_ai_overrides": {**(base["beacon_a"].get("pre_ai_overrides") or {}), **overrides},
        "beacon_a.profile": args.profile or base["beacon_a"].get("profile"),
        "beacon_a.min_frame_prob": min(THRESHOLDS)})
    log.info("%-22s %-11s %5s %9s %8s %8s  %s", "film", "kategoria", "próg", "1.kand ms", "czułość", "fałszywe",
             "tryb oświetlenia")
    for video in args.videos:
        label_path = find_labels(video, resolve_path("labels"))
        if label_path is None:
            log.info("%-22s brak oznaczeń – pomijam", video.name)
            continue
        labels = load_labels(label_path)
        scores, modes = frame_scores(video, config)
        mode = ", ".join(f"{m} {n}" for m, n in modes.most_common(2))
        for thr in THRESHOLDS:
            m = metrics(scores, labels.intervals, thr)
            log.info("%-22s %-11s %5.1f %9s %8s %8s  %s", video.name[:22], labels.category[:11], thr,
                     fmt(m["ttfc_ms"]), fmt(m["recall"], True), fmt(m["fp_rate"], True), mode)


if __name__ == "__main__":
    main()
