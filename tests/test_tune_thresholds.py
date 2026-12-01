"""Strojenie progów: siatka, ograniczenia, ranking, przebieg z udawanym pipeline'em."""
import json
from types import SimpleNamespace

from scripts.tune_thresholds import combinations, evaluate_combo, format_table, meets_constraints, rank
from src.eval.labels import Interval, VideoLabels, save_labels

TUNING = {"max_false_alarm_rate": 0.05, "max_false_episodes": None, "max_ttal_ms": 500, "max_missed_intervals": 0}


def test_combinations_skip_low_not_below_high():
    combos = combinations({"feature_classifier.low": [0.3, 0.8], "feature_classifier.high": [0.8],
                           "temporal.on_delay_s": [0.0, 0.1]})
    assert len(combos) == 2 and all(c["feature_classifier.low"] == 0.3 for c in combos)


def test_constraints_and_ranking_prefer_valid_then_f1():
    good = {"params": {"a": 1}, "f1": 0.8, "false_alarm_rate": 0.01, "false_episodes": 0, "ttal_mean_ms": 300,
            "missed_intervals": 0, "fps_pipeline": 50.0}
    better_but_slow = {**good, "params": {"a": 2}, "f1": 0.9, "ttal_mean_ms": 900}
    assert meets_constraints(good, TUNING) and not meets_constraints(better_but_slow, TUNING)
    assert meets_constraints({**good, "ttal_mean_ms": None}, {**TUNING, "max_ttal_ms": None})
    ranked = rank([better_but_slow, good], TUNING)
    assert ranked[0]["params"] == {"a": 1} and "tak" in format_table(ranked).splitlines()[2]


def test_evaluate_combo_with_fake_pipeline(tmp_path):
    labels = save_labels(VideoLabels("film.mp4", "positive", [Interval(1.0, 2.0)]), tmp_path / "film.json")
    seen = []

    def fake_run(video, config, overrides, output_dir, max_frames):
        seen.append(overrides)
        output_dir.mkdir(parents=True)
        on = overrides["temporal.on_delay_s"]
        rows = [{"frame_id": i, "timestamp_s": i / 10, "emergency_active": 1.0 + on <= i / 10 <= 2.0}
                for i in range(30)]
        (output_dir / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return SimpleNamespace(jsonl_path=output_dir / "frames.jsonl", stats={"fps_pipeline": 99.0, "video_fps": 10})

    result = evaluate_combo({"temporal.on_delay_s": 0.2}, [(tmp_path / "film.mp4", labels)], {}, tmp_path / "c",
                            None, fake_run)
    assert seen[0]["output.write_video"] is False and result["ttal_mean_ms"] == 200.0
    assert result["false_alarm_rate"] == 0.0 and result["fps_pipeline"] == 99.0
