#!/usr/bin/env bash
# Smoke test: CLI na krótkim filmie na każdym dostępnym urządzeniu (CPU/GPU/NPU).
# Sprawdza, czy powstały wideo i JSONL i czy przy DOMYŚLNYM configu pojawił się alarm
# (nocny film syntetyczny – kogut miga 2–5 s).
# Gałąź main ma ZAWSZE przechodzić ten test.
#
# Użycie: bash scripts/offline_smoke_test.sh [film.mp4]
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows
[ -x "$PY" ] || PY="python3"

VIDEO="${1:-videos/synthetic_night.mp4}"
# Film syntetyczny nie ma aut, a domyślny config wymaga auta pod plamą -> preset `mechanika` (stara kaskada).
export EVD_PRESET="${EVD_PRESET:-mechanika}"
if [ ! -f "$VIDEO" ]; then
  echo "Brak $VIDEO – generuję nocny film syntetyczny"
  "$PY" scripts/make_synthetic_video.py "$VIDEO" --night
fi

DEVICES=$("$PY" -c "import openvino as ov; print(' '.join(d for d in ov.Core().available_devices if d.split('.')[0] in ('CPU','GPU','NPU')))")
FAILED=0
for DEV in $DEVICES; do
  OUT="outputs/smoke_${DEV}"
  rm -rf "$OUT"
  echo "=== $DEV ==="
  if "$PY" -m src.pipeline.run_video "$VIDEO" --device "$DEV" --out "$OUT" --max-frames 150; then
    LINES=$(wc -l < "$OUT/frames.jsonl" | tr -d ' ')
    ALARMS=$(grep -c '"emergency_active": true' "$OUT/frames.jsonl" || true)
    if [ "$ALARMS" -eq 0 ]; then
      echo "[BŁĄD] $DEV: ani jednej klatki z alarmem (kogut miga 2–5 s) – regresja detekcji"; FAILED=1
    elif [ -s "$OUT/annotated.mp4" ] && [ "$LINES" -gt 0 ]; then
      FPS=$("$PY" -c "import json; print(json.load(open('$OUT/stats.json'))['fps_pipeline'])")
      echo "[ OK ] $DEV: $LINES klatek, $ALARMS z alarmem, $FPS FPS"
    else
      echo "[BŁĄD] $DEV: brak wideo albo pusty JSONL"; FAILED=1
    fi
  else
    echo "[BŁĄD] $DEV: pipeline się wysypał"; FAILED=1
  fi
done
exit $FAILED
