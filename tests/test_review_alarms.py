"""Zdarzenia alarmowe z frames.jsonl (scripts/review_alarms.py)."""
from scripts.review_alarms import alarm_events


def row(t, conf=None):
    vehicles = [{"confidence": conf, "box_2d": [0, 0, 10, 10]}] if conf is not None else []
    return {"timestamp_s": t, "emergency_active": conf is not None, "vehicles": vehicles}


def test_alarm_events_grouping_and_peak():
    rows = [row(0.0), row(1.0, 0.4), row(1.5, 0.9), row(2.0, 0.5), row(10.0, 0.3), row(11.0)]
    events = alarm_events(rows, gap_s=2.0)
    assert [(e.start_s, e.end_s, e.peak_s, e.peak_conf) for e in events] == [(1.0, 2.0, 1.5, 0.9),
                                                                              (10.0, 10.0, 10.0, 0.3)]
    assert alarm_events([row(0.0), row(1.0)], 2.0) == []
