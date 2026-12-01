#!/usr/bin/env bash
# Ponowny trening modelu po zmianie danych (nowe negatywy, audyt, nowe zbiory) – jednym poleceniem:
#   remap -> merge -> check_labels -> trening -> eksport FP16/INT8.
#
# Użycie:  bash scripts/retrain.sh vehicle            # albo: lightbar
#          bash scripts/retrain.sh vehicle --trial    # najpierw próbnie (3 epoki, szacowany czas)
# Wynik:   runs/<model>/<czas>/ (wykresy) i models/<model>/<model>_fp16|int8/best.xml
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?podaj model: vehicle albo lightbar}"
TRIAL="${2:-}"
PY=".venv/bin/python"

echo "== 1/4 dane: remap + merge ($MODEL)"
$PY -m src.data.remap
$PY -m src.data.merge --model "$MODEL"
$PY scripts/check_labels.py --merged || true          # ostrzeżenia nie przerywają

echo "== 2/4 trening ($MODEL $TRIAL)"
$PY -m src.train.train --model "$MODEL" $TRIAL 2>&1 | tee "/tmp/retrain_$MODEL.log"
BEST=$(grep -o "Najlepsze wagi: .*best.pt" "/tmp/retrain_$MODEL.log" | sed 's/Najlepsze wagi: //')
[ -n "$TRIAL" ] && { echo "Próbny przebieg gotowy: $BEST"; exit 0; }

echo "== 3/4 eksport OpenVINO ($BEST)"
$PY -m src.train.export --model "$MODEL" --weights "$BEST"

echo "== 4/4 gotowe. Żeby użyć modelu, w config.yaml -> detector.models.${MODEL}_model:"
echo "   model_xml: models/$MODEL/${MODEL}_fp16/best.xml  (num_model_classes: 1, names z data/class_map.yaml)"
