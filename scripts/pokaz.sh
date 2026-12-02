#!/usr/bin/env bash
# Pokaz na laptopie (HP EliteBook 840 G11, Core Ultra 7 165U) – jedno krótkie polecenie.
#
#   bash scripts/pokaz.sh videos/film.mp4            # okno na żywo, preset demo (config.yaml -> presets):
#                                                    # sieci na iGPU, tryb powtarzalny = decyzje jak na Macu
#   bash scripts/pokaz.sh videos/film.mp4 szybko     # tryb asynchroniczny: wyższy FPS, ale na wolniejszym
#                                                    # CPU część wykryć YOLO przychodzi później (gorsza jakość)
#   bash scripts/pokaz.sh videos/film.mp4 cpu        # wszystko na CPU (gdy GPU sprawia kłopot)
#   bash scripts/pokaz.sh videos/film.mp4 plik       # bez okna: annotated.mp4 + frames.jsonl w outputs/pokaz_<film>/
#   bash scripts/pokaz.sh videos/film.mp4 fps        # pomiar FPS całego pipeline'u (bez okna i bez zapisu wideo)
# Opcje można łączyć, np.: bash scripts/pokaz.sh videos/film.mp4 cpu fps
# W oknie: spacja = pauza, q / Esc = wyjście.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
VIDEO="${1:?podaj film, np. bash scripts/pokaz.sh videos/skrzyzowanie.mp4}"
[ -f "$VIDEO" ] || { echo "Nie ma pliku: $VIDEO (lista: ls videos)"; exit 1; }
NAME="$(basename "$VIDEO" .mp4)"
PRESET=(--preset demo); MODE=(); RUN=(--mode live --explain --set output.draw.show_mask=false)
for arg in "${@:2}"; do
  case "$arg" in
    szybko) MODE=(--set full_frame.async_inference=true --set deterministic=false) ;;
    cpu) PRESET=(--preset cpu --deterministic --set detector.models.vehicle_model.enabled=false) ;;
    plik) RUN=(--explain --out "outputs/pokaz_$NAME") ;;
    fps) RUN=(--no-video --out "outputs/pokaz_fps_$NAME") ;;
    *) echo "Nieznana opcja: $arg (szybko / cpu / plik / fps)"; exit 1 ;;
  esac
done
echo "Film: $VIDEO  |  ${PRESET[*]}  |  ${MODE[*]:-tryb powtarzalny}"
"$PY" -m src.pipeline.run_video "$VIDEO" "${PRESET[@]}" "${MODE[@]}" "${RUN[@]}" 2>&1 \
  | grep -v -E "objc\[|libva info" | grep -E "Gotowe|ERROR|Error|Traceback|BŁĄD|^  |Wideo|Koder" || true
