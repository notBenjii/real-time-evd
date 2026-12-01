"""Klasyfikator cech (tryb model): wektor cech, zbieranie z debug.jsonl, trening -> OpenVINO, runtime."""
import json

import numpy as np
import pytest

from scripts.collect_features import candidate_rows, write_csv
from src.config import load_config, merge_overrides
from src.eval.labels import Interval, VideoLabels
from src.fusion.feature_classifier import FeatureClassifier
from src.fusion.feature_vector import FEATURE_NAMES, area_frac, feature_vector
from src.types import BeaconCandidate, Box

LABELS = VideoLabels("film.mp4", "positive", [Interval(1.0, 2.0)])


def test_vector_missing_flags_colors_and_clipping():
    v = dict(zip(FEATURE_NAMES, feature_vector({"score_a": 0.9, "frequency_hz": 99.0, "color": "blue"},
                                               0.25, 1e-3)))
    assert v["frequency_hz"] == 20.0 and v["frequency_hz_missing"] == 0.0     # przycięte
    assert v["brightness"] == 0.0 and v["brightness_missing"] == 1.0          # brak cechy
    assert v["color_blue"] == 1.0 and v["color_red"] == 0.0 and v["color_missing"] == 0.0
    assert v["log_area_frac"] == pytest.approx(-3.0) and v["y_frac"] == 0.25
    other = dict(zip(FEATURE_NAMES, feature_vector({"color": "violet"}, 0.5, 1e-3)))
    assert other["color_other"] == 1.0
    assert area_frac(None, 100.0, 10.0) == 1.0 and area_frac(0.0, 1.0, 10.0) > 0


def write_run(tmp_path, records):
    run = tmp_path / "run"
    run.mkdir()
    (run / "stats.json").write_text(json.dumps({"video": "videos/film.mp4", "source_resolution": [1280, 720],
                                                "work_resolution": [640, 360]}))
    (run / "debug.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return run


def record(t, frame_id, color="blue"):
    cand = {"track_id": 1, "box": [600, 100, 640, 120], "score_a": 0.7, "zone": "UNSURE", "alarm": False,
            "features": {"color": color, "frequency_hz": 3.0, "blob_area": 100.0}}
    return {"frame_id": frame_id, "timestamp_s": t, "candidates": [cand]}


def test_collect_rows_weak_labels_and_resolution_independent_features(tmp_path):
    run = write_run(tmp_path, [record(0.5, 15), record(1.5, 45)])
    rows = list(candidate_rows(run, LABELS, every=1))
    assert [r["label"] for r in rows] == [0, 1] and rows[0]["label_source"] == "auto"
    assert rows[0]["y_frac"] == pytest.approx(110 / 720, abs=1e-5)                 # ramka w pikselach oryginału
    assert rows[0]["log_area_frac"] == pytest.approx(np.log10(100.0 / 360 ** 2), abs=1e-5)  # blob_area: robocza


def synthetic_csv(tmp_path, n=200):
    """Dwa „filmy”: koguty niebieskie i szybkie (1), kierunkowskazy pomarańczowe i wolne (0)."""
    rng, rows = np.random.default_rng(0), []
    for i in range(n):
        positive = i % 2
        features = {"score_a": rng.uniform(0.3, 1.0), "color": "blue" if positive else "amber",
                    "frequency_hz": rng.uniform(3, 6) if positive else rng.uniform(1, 2)}
        vec = feature_vector(features, rng.uniform(0.1, 0.9), 1e-4)
        rows.append({"video": f"v{i % 4 // 2}", "frame_id": i, "timestamp_s": i / 30, "track_id": i, "zone": "",
                     "alarm": 0, "label": positive, "label_source": "auto", "thumb": "",
                     **dict(zip(FEATURE_NAMES, vec.tolist()))})
    return write_csv(rows, tmp_path / "f.csv")


def test_train_export_matches_sklearn_and_runs_in_classifier(tmp_path):
    pytest.importorskip("sklearn")
    from scripts.train_feature_classifier import (build_openvino, cross_validate, folded_weights, load_rows,
                                                  make_model, save)
    import openvino as ov
    x, y, groups = load_rows([synthetic_csv(tmp_path)], only_manual=False)
    assert cross_validate(x, y, groups, 1.0)["split"] == "film"
    model = make_model(1.0).fit(x, y)
    w, b = folded_weights(model)
    xml = tmp_path / "fc" / "feature_classifier.xml"
    save(build_openvino(w, b), w, b, {}, {}, xml)
    ov_prob = ov.Core().compile_model(xml, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})({0: x})[0][:, 0]
    diff = np.abs(ov_prob - model.predict_proba(x)[:, 1]).max()
    assert diff < 1e-4, f"OpenVINO != sklearn (maks. różnica {diff})"
    params = merge_overrides(load_config(), {"feature_classifier.mode": "model",
                                             "feature_classifier.model_xml": str(xml)})["feature_classifier"]
    classifier = FeatureClassifier(params, fps=30)
    beacon = BeaconCandidate(0, Box(100, 50, 110, 56), 0.9, 1, {"color": "blue", "frequency_hz": 4.5})
    blinker = BeaconCandidate(0, Box(100, 250, 110, 256), 0.9, 2, {"color": "amber", "frequency_hz": 1.5})
    assert classifier.score(beacon, 360) > 0.5 > classifier.score(blinker, 360)
    assert classifier.fired_rules(beacon, 360) == ["model"]


def test_model_mode_rejects_missing_or_mismatched_model(tmp_path):
    params = merge_overrides(load_config(), {"feature_classifier.mode": "model",
                                             "feature_classifier.model_xml": str(tmp_path / "x.xml")})
    with pytest.raises(FileNotFoundError):
        FeatureClassifier(params["feature_classifier"])
    (tmp_path / "x.xml").write_text("<net/>")
    (tmp_path / "x.json").write_text(json.dumps({"feature_names": ["inna_cecha"]}))
    with pytest.raises(ValueError, match="innych cechach"):
        FeatureClassifier(params["feature_classifier"])
