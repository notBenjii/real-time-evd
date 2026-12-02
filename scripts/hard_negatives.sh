#!/usr/bin/env bash
# Cały proces „trudne negatywy -> dotrenowanie” jednym poleceniem, krok po kroku.
# USTAWIENIA są niżej – zmieniaj śmiało (filmy, limity, wariant).
#
#   bash scripts/hard_negatives.sh                 # wszystko od początku
#   bash scripts/hard_negatives.sh --from collect  # od wybranego kroku: run | collect | review | apply | train | check
#   bash scripts/hard_negatives.sh --only review   # tylko jeden krok
#
# Kroki:
#   run      – system przelicza filmy treningowe (zapisuje alarmy w debug.jsonl)
#   collect  – wycinki z fałszywych alarmów -> datasets/raw/hard_negatives/review/
#   review   – Finder: USUŃ wycinki z PRAWDZIWYM kogutem, potem Enter
#   apply    – przejrzane negatywy -> zbiory treningowe
#   train    – dotrenowanie obu modeli (osobne okno z paskiem postępu) + eksport OpenVINO
#   check    – KPI na filmach testowych (czy fałszywych alarmów mniej)
set -euo pipefail
cd "$(dirname "$0")/.."

# ============================ USTAWIENIA ============================
# Filmy bez koguta do TRENINGU (bez .mp4). Muszą mieć labels/<film>.json z category: negative
# i NIE mogą być w labels/split.yaml -> test.
TRAIN_FILMS="38g7n3o2TYM,3gex5loSmO4,4FhheAZ4xSk,4xGBYX41_AE,7h_W6YsIAiE,BMNl1NpgzAg,DOy90htuU9w,TlH3YoGhh3c,a_TudWdp6XM,b46uxQq8M5g,kGcTtBCJQj4,kqjR6fp8SrU,sLtJcXppOEc,qOVbTVjGxpY"
# Filmy TESTOWE do sprawdzenia po treningu (negatywy z labels/split.yaml -> test + pozytyw).
TEST_FILMS="ZYyXhVjlq5U,7W_P0cf2sDw,PF26L8FEIU8,VoVgi0P6z2k,nagranie2,skrzyzowanie"
MAX_FRAMES=18000      # ile klatek z każdego filmu (18000 ≈ 10 min przy 30 FPS); pusty = cały film
PER_FILM=60           # najwyżej tyle klatek z alarmem z jednego filmu
MIN_GAP_S=2.0         # odstęp między wybranymi klatkami (żeby nie brać 30 razy tego samego)
MAX_VEHICLE=150       # najwyżej tyle całych klatek do modelu pojazdów (~25% jego zbioru)
FINETUNE="--finetune" # "--finetune" = od naszych best.pt (szybciej); "" = od zera (wagi COCO)
MODELS="all"          # all | vehicle | lightbar
# ===================================================================

STEPS=(run collect review apply train check)
FROM="run"; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    *) echo "Nieznana opcja: $1"; exit 1 ;;
  esac
done
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
RUN_DIR_FILE="datasets/raw/hard_negatives/last_run.txt"   # które outputs/all_* zbierać w kroku collect (po linii)

should_run() {   # czy krok $1 ma się wykonać (wg --from / --only)
  [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ]; return; }
  local started=0
  for s in "${STEPS[@]}"; do [ "$s" = "$FROM" ] && started=1; [ "$s" = "$1" ] && return $((1 - started)); done
  return 1
}

step_run() {
  echo "== run: system na filmach treningowych"
  bash scripts/run_all.sh --no-video ${MAX_FRAMES:+--max-frames "$MAX_FRAMES"} --only "$TRAIN_FILMS"
  mkdir -p "$(dirname "$RUN_DIR_FILE")"
  ls -td outputs/all_* | head -1 > "$RUN_DIR_FILE"
}

step_collect() {
  local runs; runs=$(cat "$RUN_DIR_FILE" 2>/dev/null || ls -td outputs/all_* | head -1)   # jeden katalog na linię
  echo "== collect: wycinki z alarmów w:" $runs
  # Filmy już zebrane są pomijane (Twój przegląd zostaje). Od nowa: rm -rf datasets/raw/hard_negatives/{review,frames}
  $PY scripts/mine_negatives.py collect $runs --per-film "$PER_FILM" --min-gap-s "$MIN_GAP_S" 2>&1 | grep -v objc
}

step_review() {
  local dir=datasets/raw/hard_negatives/review
  echo "== review: $(ls "$dir" | wc -l | tr -d ' ') wycinków w $dir"
  echo "   USUŃ (Cmd+Backspace w Finderze) TYLKO te, na których jest PRAWDZIWY kogut / pojazd uprzywilejowany."
  echo "   Wszystko inne (światła stopu, latarnie, reklamy) ZOSTAW – to są negatywy do treningu."
  echo "   Wskazówka: Finder -> widok ikon (Cmd+1), suwak wielkości ikon w prawym dolnym rogu."
  command -v open >/dev/null && open "$dir"
  read -r -p "   Gotowe? Enter = dalej, Ctrl+C = przerwij (wrócisz: --from apply) "
}

step_apply() {
  echo "== apply: negatywy -> zbiory"
  $PY scripts/mine_negatives.py apply --max-vehicle "$MAX_VEHICLE" 2>&1 | grep -v objc
}

step_train() {
  echo "== train: $MODELS $FINETUNE (pasek postępu w osobnym oknie)"
  bash scripts/retrain.sh "$MODELS" $FINETUNE
}

step_check() {
  echo "== check: KPI na filmach testowych"
  bash scripts/check_quality.sh --only "$TEST_FILMS"
}

START=$(date +%s)
for s in "${STEPS[@]}"; do should_run "$s" && "step_$s"; done
echo "Koniec po $(( ($(date +%s) - START) / 60 )) min."
