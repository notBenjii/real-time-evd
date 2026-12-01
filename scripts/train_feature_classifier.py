"""Trening klasyfikatora cech (LogisticRegression) z CSV ze scripts/collect_features.py -> OpenVINO IR.

Model: standaryzacja + regresja logistyczna (sklearn, tylko tutaj). Do runtime zapisujemy go jako
mały model OpenVINO (MatMul -> Add -> Sigmoid, standaryzacja wliczona w wagi), więc runtime
nie potrzebuje sklearn, a cała inferencja zostaje w OpenVINO.

Ocena: podział WEDŁUG FILMU (żaden film nie jest naraz w treningu i teście), gdy filmów >= 2;
inaczej 5-krotna walidacja krzyżowa. Raport: P / R / F1 przy progu 0.5, AUC, wagi cech.

  python scripts/train_feature_classifier.py data/features/features_*.csv
  python scripts/train_feature_classifier.py data/features/a.csv --C 0.5 --only-manual

Wynik: config.yaml -> feature_classifier.model_xml (+ .json z cechami i metrykami).
Włączenie: feature_classifier.mode: model (progi low/high działają jak dla reguł – na p(kogut)).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openvino as ov  # noqa: E402
from openvino import opset13 as ops  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.fusion.feature_vector import FEATURE_NAMES  # noqa: E402

log = logging.getLogger("train_feature_classifier")


def load_rows(paths: list[Path], only_manual: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X (wektory cech), y (etykiety), groups (film) ze wszystkich CSV."""
    rows = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            rows += [r for r in csv.DictReader(f) if not only_manual or r["label_source"] == "manual"]
    if not rows:
        raise SystemExit("Brak wierszy do treningu.")
    missing = set(FEATURE_NAMES) - set(rows[0])
    if missing:
        raise SystemExit(f"CSV bez kolumn {sorted(missing)} – zbierz dane ponownie (collect_features.py)")
    x = np.array([[float(r[n]) for n in FEATURE_NAMES] for r in rows], np.float32)
    return x, np.array([int(r["label"]) for r in rows]), np.array([r["video"] for r in rows])


def make_model(c: float) -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000))


def cross_validate(x: np.ndarray, y: np.ndarray, groups: np.ndarray, c: float) -> dict[str, Any]:
    """Prawdopodobieństwa „poza próbą”: podział wg filmu (>= 2 filmy) albo 5-krotny stratyfikowany."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
    by_video = len(set(groups)) >= 2
    splitter = LeaveOneGroupOut() if by_video else StratifiedKFold(5, shuffle=True, random_state=0)
    prob = cross_val_predict(make_model(c), x, y, cv=splitter, groups=groups if by_video else None,
                             method="predict_proba")[:, 1]
    pred = (prob >= 0.5).astype(int)
    auc = roc_auc_score(y, prob) if len(set(y)) == 2 else None
    return {"split": "film" if by_video else "5-fold", "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4), "auc": None if auc is None else round(auc, 4)}


def folded_weights(model: Any) -> tuple[np.ndarray, float]:
    """Standaryzacja wliczona w wagi: w·(x-m)/s + b = (w/s)·x + (b - Σ w·m/s)."""
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    w = lr.coef_[0] / scale
    return w.astype(np.float32), float(lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scale))


def build_openvino(w: np.ndarray, b: float) -> ov.Model:
    """Wejście [N, liczba cech] float32 -> wyjście [N, 1] = p(kogut)."""
    x = ops.parameter([-1, len(w)], ov.Type.f32, name="features")
    logits = ops.add(ops.matmul(x, ops.constant(w.reshape(-1, 1)), False, False),
                     ops.constant(np.array([b], np.float32)))
    out = ops.sigmoid(logits)
    out.output(0).get_tensor().set_names({"probability"})
    return ov.Model([out], [x], "feature_classifier")


def save(model: ov.Model, w: np.ndarray, b: float, metrics: dict, info: dict, xml: Path) -> None:
    """IR + metadane (lista cech MUSI się zgadzać z runtime – sprawdzane przy starcie)."""
    xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, xml, compress_to_fp16=False)
    weights = dict(sorted(zip(FEATURE_NAMES, map(float, w)), key=lambda kv: -abs(kv[1])))
    meta = {"feature_names": FEATURE_NAMES, "bias": b, "weights_raw": weights, "metrics": metrics, **info}
    xml.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Zapisano %s (+ .json)", xml)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--C", type=float, default=1.0, help="siła regularyzacji (mniej = prostszy model)")
    parser.add_argument("--only-manual", action="store_true", help="tylko wiersze poprawione ręcznie")
    parser.add_argument("--out", type=Path, default=resolve_path(config["feature_classifier"]["model_xml"]))
    args = parser.parse_args()
    x, y, groups = load_rows(args.csv, args.only_manual)
    if len(set(y)) < 2:
        raise SystemExit("Potrzebne obie klasy (etykiety 0 i 1).")
    metrics = cross_validate(x, y, groups, args.C)
    log.info("Ocena (%s): P=%s R=%s F1=%s AUC=%s", metrics["split"], metrics["precision"], metrics["recall"],
             metrics["f1"], metrics["auc"])
    model = make_model(args.C).fit(x, y)
    w, b = folded_weights(model)
    info = {"samples": int(len(y)), "positives": int(y.sum()), "videos": sorted(set(groups)), "C": args.C,
            "trained": f"{datetime.now():%Y-%m-%d %H:%M}", "csv": [str(p) for p in args.csv]}
    save(build_openvino(w, b), w, b, metrics, info, args.out)


if __name__ == "__main__":
    main()
