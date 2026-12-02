#!/usr/bin/env bash
# Sprawdzenie jakości jednym poleceniem:
#   1) wszystkie filmy z videos/ przez system (scripts/run_all.sh, bez zapisu wideo – szybciej),
#   2) KPI dla filmów z oznaczeniami (labels/),
#   3) arkusze miniatur alarmów + fałszywe alarmy na godzinę (scripts/review_alarms.py).
#
# Użycie:
#   bash scripts/check_quality.sh                       # wariant B (model kogutów wymagany)
#   bash scripts/check_quality.sh --variant C           # inne warianty: A / B / C
#   bash scripts/check_quality.sh --only 4xGBYX41_AE,PF26L8FEIU8      # tylko wybrane filmy
#   bash scripts/check_quality.sh --max-frames 900      # szybki test: pierwsze 30 s każdego filmu
# Wynik: outputs/all_<czas>/ – kpi.txt, review_summary.txt, <film>/review.jpg
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
START=$(date +%s)

bash scripts/run_all.sh --no-video "$@"

echo
echo "== Arkusze alarmów (na filmach bez koguta każde zdarzenie = fałszywy alarm)"
"$PY" scripts/review_alarms.py latest 2>&1 | grep -v "objc"

OUT=$(ls -td outputs/all_* | head -1)
echo
echo "Gotowe w $(( ($(date +%s) - START) / 60 )) min. Wyniki: $OUT"
echo "  KPI (oznaczone filmy):   $OUT/kpi.txt"
echo "  alarmy na godzinę:       $OUT/review_summary.txt"
echo "  miniatury alarmów:       $OUT/<film>/review.jpg"
command -v open >/dev/null && open "$OUT" || true      # Mac: otwiera katalog w Finderze
