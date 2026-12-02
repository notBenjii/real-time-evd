#!/usr/bin/env bash
# Ponowny trening modelu po zmianie danych (nowe negatywy, audyt, nowe zbiory) – jednym poleceniem:
#   remap -> merge -> check_labels -> trening -> eksport FP16/INT8.
# Na Macu otwiera osobne okno Terminala z paskiem postępu i szacowanym końcem (scripts/train_progress.py).
#
# Użycie:  bash scripts/retrain.sh vehicle               # albo: lightbar, all (= vehicle, potem lightbar)
#          bash scripts/retrain.sh vehicle --trial       # najpierw próbnie (3 epoki, szacowany czas)
#          bash scripts/retrain.sh all --finetune        # dotrenowanie od naszych ostatnich best.pt (szybciej)
#          NO_WINDOW=1 bash scripts/retrain.sh vehicle   # bez okna podglądu
# Podgląd ręcznie (np. w drugim terminalu):  python scripts/train_progress.py --wait-new
# Wynik:   runs/<model>/<czas>/ (wykresy) i models/<model>/<model>_fp16|int8/best.xml
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET="${1:?podaj model: vehicle, lightbar albo all}"
TRIAL=""; FINETUNE=0
for arg in "${@:2}"; do
  case "$arg" in
    --trial) TRIAL="--trial" ;;
    --finetune) FINETUNE=1 ;;
    *) echo "Nieznana opcja: $arg"; exit 1 ;;
  esac
done
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
[ "$TARGET" = "all" ] && MODELS=(vehicle lightbar) || MODELS=("$TARGET")

open_progress_window() {
  [ -n "${NO_WINDOW:-}" ] && return 0
  command -v osascript >/dev/null || { echo "Podgląd: python scripts/train_progress.py --wait-new"; return 0; }
  osascript -e "tell application \"Terminal\" to do script \"cd '$PWD' && $PY scripts/train_progress.py --model $TARGET --wait-new\"" \
            -e 'tell application "Terminal" to activate' >/dev/null
}

last_best() {   # ostatnie pełne (nie próbne) best.pt danego modelu
  ls -td runs/"$1"/2*/weights/best.pt 2>/dev/null | head -1
}

retrain_one() {
  local model="$1" weights_arg=() best log="/tmp/retrain_$1.log"
  if [ "$FINETUNE" = 1 ]; then
    best=$(last_best "$model"); [ -n "$best" ] || { echo "Brak runs/$model/*/weights/best.pt do dotrenowania"; exit 1; }
    weights_arg=(--weights "$best"); echo "   dotrenowanie od $best"
  fi
  echo "== 1/4 dane: merge ($model)"
  $PY -m src.data.merge --model "$model"
  $PY scripts/check_labels.py --merged || true          # ostrzeżenia nie przerywają

  echo "== 2/4 trening ($model $TRIAL)"
  $PY -m src.train.train --model "$model" $TRIAL "${weights_arg[@]+"${weights_arg[@]}"}" 2>&1 | tee "$log"
  BEST=$(grep -o "Najlepsze wagi: .*best.pt" "$log" | sed 's/Najlepsze wagi: //')
  [ -n "$TRIAL" ] && { echo "Próbny przebieg gotowy: $BEST"; return 0; }

  echo "== 3/4 eksport OpenVINO ($BEST)"
  $PY -m src.train.export --model "$model" --weights "$BEST"
  echo "== 4/4 $model gotowy: models/$model/${model}_fp16/best.xml (config.yaml już na niego wskazuje)"
}

echo "== remap zbiorów (wspólny dla obu modeli)"
$PY -m src.data.remap
open_progress_window
START=$(date +%s)
for model in "${MODELS[@]}"; do retrain_one "$model"; done
echo "Wszystko gotowe w $(( ($(date +%s) - START) / 60 )) min."
