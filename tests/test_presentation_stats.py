"""Agregaty raportu na prezentację (scripts/presentation_stats.py)."""
from scripts.presentation_stats import false_alarms_per_hour, funnel_total, kpi_summary


def eval_row(category, tp=0, fp=0, fn=0, tn=0, ttal=None):
    return {"category": category, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "ttal_ms": ttal or []}


def test_false_alarms_per_hour_only_on_negatives():
    rows = [{"category": "negative", "minutes": 30.0, "events": 3},
            {"category": "hard_negative_dashcam", "minutes": 30.0, "events": 1},
            {"category": "positive", "minutes": 60.0, "events": 9}, {"category": None, "minutes": 60.0, "events": 7}]
    assert false_alarms_per_hour(rows) == {"videos": 2, "hours": 1.0, "events": 4, "per_hour": 4.0}


def test_funnel_before_after_and_real_yolo_runs():
    rows = [{"funnel": {"0_klatki": 100, "0_klatki_bez_kandydatow": 60, "6_klatki_z_alarmem": 5,
                        "3_weryfikacja_YOLO": 400}, "yolo_runs": 20}]
    f = funnel_total(rows)
    assert f["frames_with_part_a_candidates_pct"] == 40.0 and f["frames_with_alarm_pct"] == 5.0
    assert f["yolo_runs_per_frame"] == 0.2                         # faktyczne uruchomienia, nie kandydaci


def test_kpi_summary_pools_confusion():
    rows = [{"category": "positive", "eval": eval_row("positive", tp=8, fn=2, fp=0, tn=10, ttal=[500, 900, 700])},
            {"category": "negative", "eval": eval_row("negative", fp=5, tn=95)}]
    k = kpi_summary(rows)
    assert abs(k["precision"] - 8 / 13) < 1e-9 and k["recall"] == 0.8 and k["ttal_ms_median"] == 700
    assert abs(k["false_alarm_rate"] - 5 / 110) < 1e-9
