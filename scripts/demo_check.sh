#!/usr/bin/env bash
# Próba generalna na laptopie demo (Intel Core Ultra, Ubuntu) – JEDNO polecenie, jeden raport.
#
# Kroki (każdy niezależny – błąd jednego nie zatrzymuje reszty):
#   0. system: CPU, Ubuntu, Python, OpenVINO, urządzenia (CPU/GPU/NPU), VA-API, /dev/accel
#   1. modele (gdy brak: scripts/get_models.sh – wymaga internetu)
#   2. check_env.py                       3. runtime bez ultralytics/torch (offline)
#   4. smoke test na każdym urządzeniu    5. sama sieć: CPU / GPU / NPU, FP16 vs INT8
#   6. FPS całego pipeline'u w 1080p: presety cpu / demo / demo_x264 / demo_npu / demo_vlm, z wideo i bez
#   7. oznaczone nagrania z videos/ (preset demo) -> KPI
#
# Użycie:  bash scripts/demo_check.sh                 # pełna próba (~10–20 min)
#          bash scripts/demo_check.sh --quick         # krótsze pomiary (~3 min)
#          bash scripts/demo_check.sh --max-frames 900   # krok 7 tylko na początku filmów
# Wynik:   outputs/demo_check_<czas>/report.md (+ logi kroków) – ten katalog odeślij zespołowi.
set -uo pipefail
cd "$(dirname "$0")/.."

QUICK=0; MAXF=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1; shift ;;
    --max-frames) MAXF="--max-frames $2"; shift 2 ;;
    *) echo "Nieznana opcja: $1"; exit 2 ;;
  esac
done

PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # Windows (test skryptu)
[ -x "$PY" ] || { echo "Brak .venv – najpierw: bash scripts/setup_laptop.sh"; exit 2; }
OUT="outputs/demo_check_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
REPORT="$OUT/report.md"
REPEATS=3; ITER=200; SECONDS_1080=18
[ "$QUICK" = 1 ] && { REPEATS=1; ITER=50; SECONDS_1080=6; }
VIDEO_1080="videos/synthetic_night_1080p.mp4"
STATUS=()

# step <nazwa> <polecenie...>: log do $OUT/<nazwa>.log, wynik do tabeli w raporcie
step() {
  local name="$1"; shift
  echo "=== $name"
  if "$@" >"$OUT/$name.log" 2>&1; then STATUS+=("| $name | OK |"); echo "    OK"
  else STATUS+=("| $name | **BŁĄD** (zobacz $name.log) |"); echo "    BŁĄD -> $OUT/$name.log"; fi
}

system_info() {
  echo "data: $(date -Iseconds)"; echo "git: $(git rev-parse --short HEAD 2>/dev/null)"
  uname -a; (lsb_release -ds 2>/dev/null || cat /etc/os-release 2>/dev/null | head -2)
  (lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)") || true
  "$PY" --version
  "$PY" - <<'PY'
import openvino as ov
core = ov.Core()
print("openvino", ov.__version__)
for d in core.available_devices:
    print(f"  {d}: {core.get_property(d, 'FULL_DEVICE_NAME')}")
PY
  echo "--- VA-API"; (vainfo 2>&1 | grep -E "Driver version|VAProfileH264" | head -5) || echo "vainfo: brak"
  echo "--- NPU"; ls /dev/accel/ 2>/dev/null || echo "/dev/accel: brak (sterownik NPU?)"
}

ensure_models() {
  if "$PY" - <<'PY'
import sys
from src.config import enabled_models, load_config, resolve_path
sys.exit(any(not resolve_path(m["model_xml"]).exists() for m in enabled_models(load_config()).values()))
PY
  then echo "modele są"; else bash scripts/get_models.sh; fi
}

no_training_imports() {
  "$PY" - <<'PY'
import sys
import src.pipeline.run_video  # noqa: F401 – cały runtime
bad = [m for m in ("ultralytics", "torch", "sklearn") if m in sys.modules]
print("zaimportowane biblioteki treningowe:", bad or "brak")
sys.exit(1 if bad else 0)
PY
}

devices() {  # urządzenia OpenVINO bez dGPU innych producentów (laptop demo ma tylko Intela)
  "$PY" -c "import openvino as ov; c=ov.Core(); print(' '.join(d for d in c.available_devices if d.split('.')[0] in ('CPU','NPU') or 'Intel' in c.get_property(d,'FULL_DEVICE_NAME')))"
}

pipeline_fps() {  # presety x (z wideo / bez), przebiegi naprzemiennie
  [ -f "$VIDEO_1080" ] || "$PY" scripts/make_synthetic_video.py "$VIDEO_1080" --night --size 1920x1080 \
    --seconds "$SECONDS_1080" --labels "$OUT/labels"
  local presets="cpu demo demo_x264"
  devices | grep -q NPU && presets="$presets demo_npu"
  [ -d models/vlm ] && presets="$presets demo_vlm"       # weryfikator VLM, gdy model pobrany
  for i in $(seq "$REPEATS"); do
    for preset in $presets; do
      for video in "" "--no-video"; do
        local tag="${preset}${video:+_bez_wideo}_$i"
        "$PY" -m src.pipeline.run_video "$VIDEO_1080" --preset "$preset" $video --out "$OUT/fps/$tag" \
          >"$OUT/fps/$tag.log" 2>&1 || { echo "$tag: BŁĄD"; return 1; }
        "$PY" -c "import json; s=json.load(open('$OUT/fps/$tag/stats.json')); print('$tag', s['fps_pipeline'], 'FPS')"
      done
    done
  done
}

real_videos() {  # wszystkie oznaczone nagrania (poza syntetycznymi) z presetem demo -> KPI
  local runs=()
  for video in videos/*.mp4; do
    local stem; stem="$(basename "$video" .mp4)"
    case "$stem" in synthetic*) continue ;; esac
    [ -f "labels/$stem.json" ] || continue
    "$PY" -m src.pipeline.run_video "$video" --preset demo --no-video $MAXF --out "$OUT/real/$stem" \
      >"$OUT/real/$stem.log" 2>&1 || { echo "$stem: BŁĄD"; continue; }
    runs+=("$OUT/real/$stem")
  done
  [ ${#runs[@]} -gt 0 ] || { echo "brak oznaczonych nagrań w videos/ (fetch_videos.py + labels/)"; return 1; }
  "$PY" scripts/eval_video.py "${runs[@]}"
}

mkdir -p "$OUT/fps" "$OUT/real"
step 0_system system_info
step 1_modele ensure_models
step 2_check_env "$PY" scripts/check_env.py
step 3_offline_bez_treningu no_training_imports
step 4_smoke_test bash scripts/offline_smoke_test.sh
# shellcheck disable=SC2046
step 5_siec_urzadzenia "$PY" scripts/benchmark_devices.py --devices $(devices) --iterations "$ITER"
step 6_fps_pipeline pipeline_fps
step 7_nagrania_kpi real_videos

{
  echo "# Próba generalna – $(hostname) – $(date '+%Y-%m-%d %H:%M')"
  echo; echo "| krok | wynik |"; echo "|---|---|"; printf '%s\n' "${STATUS[@]}"
  echo; echo "## System"; echo '```'; cat "$OUT/0_system.log"; echo '```'
  echo; echo "## check_env"; echo '```'; grep -E "^\[" "$OUT/2_check_env.log"; echo '```'
  echo; echo "## Smoke test"; echo '```'; grep -E "OK|BŁĄD" "$OUT/4_smoke_test.log"; echo '```'
  echo; echo "## Sama sieć (FPS)"; echo '```'; grep -E "FPS" "$OUT/5_siec_urzadzenia.log"; echo '```'
  echo; echo "## Cały pipeline, 1080p (FPS)"; echo '```'; grep -E "FPS|BŁĄD" "$OUT/6_fps_pipeline.log"; echo '```'
  echo; echo "## Oznaczone nagrania (preset demo)"; echo '```'; cat "$OUT/7_nagrania_kpi.log"; echo '```'
} >"$REPORT"

echo; echo "Raport: $REPORT"; printf '%s\n' "${STATUS[@]}"
grep -q "BŁĄD" "$REPORT" && exit 1 || exit 0
