"""Testy metryk KPI na sztucznych danych (bez wideo i modeli)."""
import json

import pytest

from scripts.eval_video import evaluate_dir, format_table, group_rows
from src.eval.labels import Interval, VideoLabels, find_labels, load_labels, save_labels
from src.eval.metrics import (aggregate, alarm_episodes, evaluate_run, false_episodes, frame_confusion,
                              ttal_per_interval)

FPS = 10


def rows_from(active_s: list[tuple[float, float]], seconds: float = 10.0) -> list[dict]:
    """Sztuczny frames.jsonl: alarm w podanych przedziałach czasu."""
    rows = []
    for frame_id in range(int(seconds * FPS)):
        t = frame_id / FPS
        on = any(a <= t <= b for a, b in active_s)
        rows.append({"frame_id": frame_id, "timestamp_s": t, "emergency_active": on,
                     "vehicles": [{"confidence": 0.9, "box_2d": [0, 0, 1, 1]}] if on else []})
    return rows


LABELS = VideoLabels("film.mp4", "positive", [Interval(2.0, 5.0, first_flash_s=2.0)])


def test_perfect_prediction():
    result = evaluate_run(rows_from([(2.0, 5.0)]), LABELS, {"video_fps": FPS})
    assert result["f1"] == 1.0 and result["false_alarm_rate"] == 0.0
    assert result["ttal_ms"] == [0.0] and result["false_episodes"] == 0


def test_delayed_alarm_ttal_and_recall():
    result = evaluate_run(rows_from([(2.5, 5.0)]), LABELS)
    assert result["ttal_ms"] == [500.0]
    assert result["recall"] == pytest.approx(26 / 31)   # 2.5..5.0 z 2.0..5.0 (klatki co 0.1 s)
    assert result["precision"] == 1.0


def test_missed_interval():
    result = evaluate_run(rows_from([]), LABELS)
    assert result["ttal_ms"] == [None] and result["missed_intervals"] == 1
    assert result["recall"] == 0.0 and result["precision"] is None and result["f1"] is None


def test_false_episode_detected_and_counted():
    rows = rows_from([(2.0, 5.0), (7.0, 7.5)])
    result = evaluate_run(rows, LABELS, {"video_fps": FPS})
    assert result["alarm_episodes"] == 2 and result["false_episodes"] == 1
    assert result["false_episode_times_s"] == [[7.0, 7.5]]
    assert result["false_episodes_per_min"] == pytest.approx(6.0)   # 1 epizod / 10 s


def test_hold_after_interval_is_not_false_episode():
    # alarm podtrzymany 0.8 s po końcu migania: klatki FP, ale epizod nie jest fałszywy
    rows = rows_from([(2.0, 5.8)])
    assert false_episodes(alarm_episodes(rows), LABELS.intervals) == []
    assert frame_confusion(rows, LABELS).fp == 8


def test_boundary_tolerance_ignores_edge_frames():
    rows = rows_from([(2.3, 5.0)])
    strict = frame_confusion(rows, LABELS)
    tolerant = frame_confusion(rows, LABELS, tolerance_s=0.3)
    assert strict.fn == 3 and tolerant.fn == 0 and tolerant.ignored > 0


def test_alarm_before_first_flash_gives_zero_ttal():
    labels = [Interval(2.0, 5.0, first_flash_s=3.0)]
    assert ttal_per_interval(rows_from([(2.0, 5.0)]), labels) == [0.0]


def test_negative_video_has_no_recall():
    labels = VideoLabels("neg.mp4", "hard_negative_dashcam", [])
    result = evaluate_run(rows_from([(1.0, 1.5)]), labels)
    assert result["recall"] is None and result["false_episodes"] == 1
    assert result["false_alarm_rate"] == pytest.approx(6 / 100)


def test_aggregate_sums_confusion_and_takes_worst_fps():
    a = evaluate_run(rows_from([(2.0, 5.0)]), LABELS, {"fps_pipeline": 40.0})
    b = evaluate_run(rows_from([(1.0, 1.5)]), VideoLabels("neg.mp4", "negative"), {"fps_pipeline": 25.0})
    total = aggregate([a, b])
    assert total["confusion"]["fp"] == 6 and total["fps_pipeline"] == 25.0
    assert total["ttal_mean_ms"] == 0.0


def test_labels_roundtrip_json_and_csv(tmp_path):
    path = save_labels(LABELS, tmp_path / "film.json")
    assert load_labels(path).intervals == LABELS.intervals
    csv_path = tmp_path / "inny.csv"
    csv_path.write_text("start_s,end_s,first_flash_s\n1.0,2.0,\n3.0,4.0,3.2\n", encoding="utf-8")
    loaded = load_labels(csv_path)
    assert loaded.category == "positive" and loaded.intervals[1].reference_s == 3.2
    assert find_labels("videos/film.mp4", tmp_path) == path


def test_invalid_labels_rejected(tmp_path):
    with pytest.raises(ValueError):
        Interval(5.0, 2.0)
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"category": "cos"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_labels(bad)


def test_evaluate_dir_end_to_end(tmp_path):
    run = tmp_path / "film_20261201-120000"
    run.mkdir()
    (run / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows_from([(2.2, 5.0)])),
                                      encoding="utf-8")
    (run / "stats.json").write_text(json.dumps({"video": "videos/film.mp4", "video_fps": FPS,
                                                "fps_pipeline": 33.3, "source_resolution": [640, 360]}))
    save_labels(LABELS, tmp_path / "labels" / "film.json")
    result = evaluate_dir(run, tmp_path / "labels", 0.0)
    assert result["ttal_ms"] == [200.0] and (run / "eval.json").exists()
    table = format_table([result] + group_rows([result]))
    assert "RAZEM" in table and "640x360 10fps" in table


def test_both_label_formats_readable_by_eval_and_frontend(tmp_path):
    from src.eval import kpi
    frontend = {"video": "a.mp4", "category": "positive", "first_flash_s": 2.1, "active_intervals": [[2.0, 5.0]]}
    (tmp_path / "a.json").write_text(json.dumps(frontend), encoding="utf-8")
    parsed = load_labels(tmp_path / "a.json")
    assert parsed.intervals == [Interval(2.0, 5.0, 2.1)]
    save_labels(LABELS, tmp_path / "b.json")            # format scripts/label_intervals.py
    assert kpi.load_labels("videos/b.mp4", str(tmp_path)) == {
        "video": "film.mp4", "category": "positive", "first_flash_s": 2.0, "active_intervals": [[2.0, 5.0]]}
