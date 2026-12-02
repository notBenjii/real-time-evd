#!/usr/bin/env bash
# Wszystkie filmy z videos/ od początku: pipeline -> wyniki w outputs/ -> tabela KPI dla oznaczonych.
#
# Użycie:
#   bash scripts/run_all.sh                 # wariant B (model kogutów wymagany), wideo z wyjaśnieniami
#   bash scripts/run_all.sh --variant C     # A = obecny config, B = + kogut wymagany, C = B + on_delay 0.5 s
#                                           # D = B + auto wymagane (COCO car/bus/truck, bez fallbacku, weto YES)
#   bash scripts/run_all.sh --no-video      # bez zapisu wideo (szybciej, czysty FPS)
#   bash scripts/run_all.sh --no-explain    # wideo bez podpisów „co system uważa za kogut”
#   bash scripts/run_all.sh --device GPU    # urządzenie OpenVINO (laptop Intel: GPU / NPU)
#   bash scripts/run_all.sh --only skrzyzowanie,nagranie2      # tylko wybrane filmy (bez .mp4)
#   bash scripts/run_all.sh --max-frames 300                   # szybki test (pierwsze 300 klatek)
#   bash scripts/run_all.sh --async         # szybciej, ale wynik zależy od obciążenia komputera
#                                           # (domyślnie --deterministic: porównania wariantów są wiarygodne)
#
# Wynik: outputs/all_<czas>/<film>/ (annotated.mp4, frames.jsonl, stats.json, debug.jsonl)
#        outputs/all_<czas>/kpi.txt  – tabela KPI (tylko filmy z labels/<film>.json)
#        outputs/all_<czas>/kpi.json – to samo do dalszej analizy
# Oglądanie: frontend (streamlit run app/streamlit_app.py) -> „Przebieg (outputs/)” albo
#            python -m src.pipeline.run_video outputs/all_<czas>/<film> --mode replay
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)

VARIANT="B"; EXPLAIN="--explain"; NOVIDEO=""; DEVICE=""; ONLY=""; MAXF=""; DETERMINISTIC="--deterministic"
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    --no-video) NOVIDEO="--no-video"; shift ;;
    --no-explain) EXPLAIN=""; shift ;;
    --device) DEVICE="--device $2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --max-frames) MAXF="--max-frames $2"; shift 2 ;;
    --async) DETERMINISTIC=""; shift ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "Nieznana opcja: $1 (pomoc: --help)"; exit 1 ;;
  esac
done

case "$VARIANT" in
  A) SETS=() ;;
  B) SETS=(--set detector.models.lightbar_model.enabled=true --set cascade.require_lightbar=true) ;;
  C) SETS=(--set detector.models.lightbar_model.enabled=true --set cascade.require_lightbar=true
           --set temporal.on_delay_s=0.5) ;;
  D) SETS=(--set detector.models.lightbar_model.enabled=true --set cascade.require_lightbar=true
           --set detector.models.car_model.enabled=true --set cascade.fallback_box.enabled=false
           --set cascade.veto_enabled=true) ;;
  *) echo "Wariant musi być A, B, C albo D"; exit 1 ;;
esac

OUT="outputs/all_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "Wariant $VARIANT ${EXPLAIN:+(z wyjaśnieniami)} -> $OUT"

RUNS=()
for VIDEO in videos/*.mp4; do
  NAME="$(basename "$VIDEO" .mp4)"
  [ "$NAME" = "synthetic" ] && continue
  if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$NAME,"* ]]; then continue; fi
  echo "== $NAME"
  # shellcheck disable=SC2086 – celowo dzielimy opcje
  if $PY -m src.pipeline.run_video "$VIDEO" --out "$OUT/$NAME" $EXPLAIN $NOVIDEO $DEVICE $MAXF $DETERMINISTIC \
       --set output.debug_jsonl=true "${SETS[@]}" 2>&1 | grep -E "Gotowe|ERROR|Error" | sed 's/.*Gotowe/   Gotowe/'; then
    RUNS+=("$OUT/$NAME")
  else
    echo "   BŁĄD – pomijam (szczegóły: uruchom ten film osobno)"
  fi
done

echo
echo "== KPI (filmy z oznaczeniami w labels/)"
if [ ${#RUNS[@]} -gt 0 ]; then
  $PY scripts/eval_video.py "${RUNS[@]}" --json "$OUT/kpi.json" 2>&1 | grep -v "objc\|INFO" | tee "$OUT/kpi.txt"
fi
echo
echo "Wyniki: $OUT   (tabela: $OUT/kpi.txt)"
