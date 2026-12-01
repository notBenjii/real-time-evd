"""Testy KPI: czas do alarmu, F1 klatkowe, odsetek fałszywych alarmów."""
import pytest

from src.eval.kpi import compute_kpi, time_to_alarm_ms


def rows(alarms, fps=10, seconds=10):
    """Klatki co 0.1 s; `alarms` = lista przedziałów [s], w których system zgłasza alarm."""
    return [{"frame_id": i, "timestamp_s": round(i / fps, 3),
             "emergency_active": any(a <= i / fps <= b for a, b in alarms)} for i in range(int(seconds * fps))]


LABELS = {"category": "positive", "first_flash_s": 2.0, "active_intervals": [[2.0, 5.0]]}


def test_perfect_detection():
    kpi = compute_kpi(rows([[2.0, 5.0]]), LABELS)
    assert kpi.f1 == 1.0 and kpi.false_alarm_rate == 0.0 and kpi.time_to_alarm_ms == 0.0


def test_late_alarm_and_tail():
    kpi = compute_kpi(rows([[2.3, 6.0]]), LABELS)
    assert kpi.time_to_alarm_ms == pytest.approx(300)
    assert kpi.recall == pytest.approx(28 / 31, abs=1e-3)       # 2.3–5.0 z 2.0–5.0
    assert kpi.false_alarm_rate == pytest.approx(10 / 69, abs=1e-3)


def test_alarm_before_flash_does_not_count_as_detection():
    assert time_to_alarm_ms(rows([[0.5, 0.8], [2.5, 3.0]]), 2.0) == pytest.approx(500)


def test_negative_video():
    kpi = compute_kpi(rows([[7.0, 7.9]]), {"category": "negative", "first_flash_s": None, "active_intervals": []})
    assert kpi.time_to_alarm_ms is None and kpi.f1 == 0.0
    assert kpi.false_alarm_rate == pytest.approx(0.1)
