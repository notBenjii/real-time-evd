#!/usr/bin/env bash
# Podgląd na żywo „co system uważa za kogut” – krótkie polecenie zamiast długiej linii.
#
# Użycie:  bash scripts/live.sh videos/film.mp4            # wariant B, tempo nagrania
#          bash scripts/live.sh videos/film.mp4 fast       # jak najszybciej
#          bash scripts/live.sh videos/film.mp4 A          # wariant A (bez modelu kogutów)
#          bash scripts/live.sh videos/film.mp4 mask       # z fioletowym zarysem maski (pas maski auta, OSD)
# W oknie: spacja = pauza, q = wyjście. Kolory: czerwony = alarm, żółty = odrzucony (powód w podpisie),
#          szary = odrzucony po cechach migania, turkusowy = model kogutów.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
VIDEO="${1:?podaj film, np. videos/PF26L8FEIU8.mp4}"
PACE="realtime"; SETS=(--set detector.models.lightbar_model.enabled=true --set cascade.require_lightbar=true)
DRAW=(--set output.draw.show_mask=false)   # bez fioletowego zarysu maski (dolny pas kadru nadal pomijany)
for arg in "${@:2}"; do
  case "$arg" in
    fast) PACE="max" ;;
    A) SETS=() ;;
    C) SETS+=(--set temporal.on_delay_s=0.5) ;;
    D) SETS+=(--set detector.models.car_model.enabled=true --set cascade.fallback_box.enabled=false
              --set cascade.veto_enabled=true) ;;   # auto wymagane (latarnie odpadają)
    mask) DRAW=() ;;                        # pokaż zarys maski statycznej (fioletowy)
  esac
done
"$PY" -m src.pipeline.run_video "$VIDEO" --mode live --pace "$PACE" --explain "${SETS[@]}" "${DRAW[@]}" 2>&1 | grep -v "objc\["
