#!/usr/bin/env bash
# Trening modelu koguta od zera na wszystkich zbiorach + kontrola przeuczenia + porównanie ze starym modelem.
# Na żywo: ten terminal = co się dzieje (krok i pasek całości), okno Terminala = pasek epok i ETA,
# okno z ramkami = co model widzi po każdej epoce (scripts/train_preview.py, CPU – trening nie zwalnia).
#
#   bash scripts/train_ai.sh                  # wszystko
#   bash scripts/train_ai.sh --from test      # od kroku: apply | data | train | export | overfit | test
#   bash scripts/train_ai.sh --only overfit   # tylko jeden krok
#
# Przeciw przeuczeniu („uczy się zasady, nie danych”):
#   - cały film VAL_FILM nigdy nie trafia do treningu – wagi wybierane są też po nim (walidacja),
#   - wycinki co >= 1 s (bez 30 prawie identycznych klatek tego samego wozu),
#   - trening od zera (wagi COCO), early stopping (train.common.patience), augmentacje Ultralytics,
#   - na końcu: wynik na niewidzianym filmie (overfit) i na 10 filmach testowych (test).
set -euo pipefail
cd "$(dirname "$0")/.."

# ============================ USTAWIENIA ============================
VAL_FILM="8Zyuo4PMsFg"     # film z kogutami TYLKO do walidacji (po przecinku, gdy więcej)
# powielenie kogutów z filmów: config.yaml -> train.lightbar.roi_dataset.video_positives_repeat
TEST_FILMS="pd_straz pd_karetka pd_policja pd_suv skrzyzowanie nagranie2 7W_P0cf2sDw PF26L8FEIU8 VoVgi0P6z2k ZYyXhVjlq5U"
BASELINE="outputs/cmp_both"   # KPI starego modelu na tym samym kodzie (z porównania wersji)
MAX_FRAMES=18000
# ===================================================================

PY=".venv/bin/python"
STEPS=(apply data train export overfit test)
WEIGHT=(2 8 70 5 5 10)      # udział kroku w pasku całości (%)
FROM="apply"; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    *) echo "Nieznana opcja: $1"; exit 1 ;;
  esac
done
STATE="runs/lightbar/.train_ai_state"   # ostatnie wagi (stare / nowe) – żeby dało się wznowić od kroku
mkdir -p runs/lightbar
START=$(date +%s)

progress() {   # pasek całości: $1 = indeks kroku (= liczba skończonych), $2 = opis
  local done=0 i bar=""
  for ((i = 0; i < $1 && i < ${#WEIGHT[@]}; i++)); do done=$((done + WEIGHT[i])); done
  for ((i = 0; i < 40; i++)); do [ $((i * 100)) -lt $((done * 40)) ] && bar+="#" || bar+="-"; done
  local label="krok $(($1 + 1))/${#STEPS[@]}: $2"
  [ "$1" -ge "${#STEPS[@]}" ] && label="$2"
  printf '\n\033[1m[%s] %3d%%  %s  (%d min od startu)\033[0m\n' "$bar" "$done" "$label" \
    "$(( ($(date +%s) - START) / 60 ))"
}

should_run() {
  [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ]; return; }
  local started=0 s
  for s in "${STEPS[@]}"; do [ "$s" = "$FROM" ] && started=1; [ "$s" = "$1" ] && return $((1 - started)); done
  return 1
}

save_state() { echo "$1=$2" >> "$STATE"; }
get_state() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

step_apply() {
  echo "Koguty z przeglądu -> zbiór; film $VAL_FILM tylko do walidacji"
  $PY scripts/mine_positives.py apply --val-films "$VAL_FILM" 2>&1 | grep -v objc
}

step_data() {
  echo "Zbiory Roboflow (remap, merge) + wycinki ROI + nasze wycinki z filmów"
  $PY -m src.data.remap 2>&1 | tail -2
  $PY -m src.data.merge --model lightbar 2>&1 | tail -2
  $PY -m src.data.make_roi_dataset 2>&1 | tail -3
  echo
  echo "Skład zbioru (datasets/lightbar_roi):"
  for split in train val val_dashcam; do
    local d="datasets/lightbar_roi/$split/labels"
    [ -d "$d" ] || continue
    local all pos vid hard
    all=$(ls "$d" | wc -l | tr -d ' ')
    pos=$(find "$d" -name '*.txt' -size +0 | wc -l | tr -d ' ')
    vid=$(ls "$d" | grep -c '^vidpos' || true)
    hard=$(ls "$d" | grep -c '^hardneg' || true)
    printf '  %-12s %6s wycinków: z kogutem %5s | koguty z NASZYCH filmów %4s | trudne negatywy %4s\n' \
      "$split" "$all" "$pos" "$vid" "$hard"
  done
}

open_window() {
  command -v osascript >/dev/null || { echo "Podgląd: $PY scripts/train_progress.py --model lightbar --wait-new"; return 0; }
  osascript -e "tell application \"Terminal\" to do script \"cd '$PWD' && $PY scripts/train_progress.py --model lightbar --wait-new\"" \
            -e 'tell application "Terminal" to activate' >/dev/null
}

step_train() {
  local old; old=$(ls -td runs/lightbar/2*/weights/best.pt 2>/dev/null | head -1)
  : > "$STATE"; save_state old "$old"
  echo "Trening od zera (wagi COCO). Stary model: ${old:-brak}"
  echo "Okna: pasek epok + ETA (Terminal) i ramki modelu na wycinkach po każdej epoce (CPU, bez spowalniania)."
  open_window
  $PY scripts/train_preview.py --wait-new > runs/lightbar/train_preview.log 2>&1 &
  local log=runs/lightbar/train_ai.log
  $PY -m src.train.train --model lightbar 2>&1 | tee "$log"
  local best; best=$(grep -o "Najlepsze wagi: .*best.pt" "$log" | sed 's/Najlepsze wagi: //' | tail -1)
  [ -n "$best" ] || { echo "Nie znalazłem best.pt w logu"; exit 1; }
  save_state new "$best"
}

step_export() {
  local new; new=$(get_state new)
  echo "Kopia obecnego modelu: models/lightbar -> models/lightbar_prev (powrót: patrz koniec)"
  rm -rf models/lightbar_prev && cp -R models/lightbar models/lightbar_prev
  $PY -m src.train.export --model lightbar --weights "$new" 2>&1 | tail -3
}

step_overfit() {
  echo "Przeuczenie? Stary vs nowy model na walidacji i na filmie $VAL_FILM, którego nowy NIE widział"
  $PY scripts/val_dashcam.py $(get_state old) $(get_state new) 2>&1 | grep -v "objc\|Ultralytics\|Speed\|Class\|all " || true
  local run; run=$(dirname "$(dirname "$(get_state new)")")
  $PY - "$run" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results.csv")))
k = lambda r, n: float(next(v for kk, v in r.items() if kk.strip() == n))
best = max(rows, key=lambda r: k(r, "metrics/mAP50(B)"))
last = rows[-1]
print(f"\nEpoki: {len(rows)}, najlepsza: {int(k(best, 'epoch'))}  (mAP50 walidacji {k(best, 'metrics/mAP50(B)'):.3f})")
print(f"Strata box: trening {k(last, 'train/box_loss'):.3f}  walidacja {k(last, 'val/box_loss'):.3f}")
gap = k(last, "val/box_loss") / max(k(last, "train/box_loss"), 1e-6)
print("Walidacja dużo gorsza od treningu (> 1.5x) – możliwe przeuczenie" if gap > 1.5
      else "Walidacja blisko treningu – brak oznak przeuczenia")
EOF
}

step_test() {
  local out="outputs/train_ai_$(date +%Y%m%d-%H%M%S)" runs=() v i=0 n
  n=$(echo $TEST_FILMS | wc -w | tr -d ' ')
  mkdir -p "$out"
  echo "System z nowym modelem na $n filmach testowych (żaden nie był w treningu) -> $out"
  for v in $TEST_FILMS; do
    i=$((i + 1)); printf '  [%2d/%d] %-16s ' "$i" "$n" "$v"
    $PY -m src.pipeline.run_video "videos/$v.mp4" --out "$out/$v" --no-video --max-frames "$MAX_FRAMES" \
      --set full_frame.async_inference=false 2>&1 | grep -o "klatki z alarmem: [0-9]*" || echo "BŁĄD"
    runs+=("$out/$v")
  done
  $PY scripts/eval_video.py "${runs[@]}" --json "$out/kpi.json" 2>&1 | grep -v "objc\|INFO" > "$out/kpi.txt"
  echo
  $PY - "$BASELINE/kpi.txt" "$out/kpi.txt" <<'EOF'
import sys
def load(p):
    d = {}
    for l in open(p):
        f = l[43:].split()
        if l[:43].strip() and len(f) >= 8:
            d[l[:43].strip()] = f
    return d
old, new = load(sys.argv[1]), load(sys.argv[2])
print(f"{'':30}{'STARY model':>28}{'NOWY model':>28}")
for k in [k for k in new if not k.startswith("[nagranie]")]:
    o, n = old.get(k), new[k]
    cell = lambda f: (f"wykryte {float(f[2])*100:4.0f}%  " if f[2] != "-" else " " * 15) + f"fałszywe {f[4]:>5}%"
    print(f"{k:30}{cell(o) if o else '-':>28}{cell(n):>28}")
EOF
  echo "Pełna tabela: $out/kpi.txt   (stary: $BASELINE/kpi.txt)"
}

for idx in "${!STEPS[@]}"; do
  s=${STEPS[$idx]}
  should_run "$s" || continue
  progress "$idx" "$s"
  "step_$s"
done
progress "${#STEPS[@]}" "koniec"
echo "Gotowe w $(( ($(date +%s) - START) / 60 )) min."
if should_run export; then
  echo "Nowy model jest już w models/lightbar (config na niego wskazuje). Gorszy? Powrót do starego:"
  echo "  rm -rf models/lightbar && mv models/lightbar_prev models/lightbar"
fi
