"""Metryki samej części A (scripts/eval_part_a.py)."""
from scripts.eval_part_a import metrics
from src.eval.labels import Interval


def test_metrics_first_candidate_recall_and_false_frames():
    scores = [(t / 10, 0.9 if 30 <= t <= 50 else (0.4 if t == 80 else 0.0)) for t in range(100)]
    m = metrics(scores, [Interval(2.0, 6.0)], 0.5)
    assert m["ttfc_ms"] == 1000                                   # od 2.0 s do 3.0 s
    assert abs(m["recall"] - 21 / 41) < 1e-9 and m["fp_rate"] == 0.0
    assert metrics(scores, [Interval(2.0, 6.0)], 0.3)["fp_rate"] == 1 / 59   # klatka 8.0 s (0.4)
    assert metrics(scores, [], 0.5)["ttfc_ms"] is None
