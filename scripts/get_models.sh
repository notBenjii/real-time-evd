#!/usr/bin/env bash
# Pobiera wytrenowane modele (OpenVINO) z GitHub Releases i rozpakowuje do models/.
# Modele są poza gitem (za duże do historii) – ten skrypt to jedno polecenie dla zespołu i laptopa.
#
# Użycie: bash scripts/get_models.sh                       # najnowsze wydanie models-*
#         bash scripts/get_models.sh models-2026-12-01     # konkretne wydanie
#         bash scripts/get_models.sh --reports             # + raporty treningów (runs/, wykresy, best.pt)
# Wymaga: gh (GitHub CLI) albo curl (repo publiczne).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="notBenjii/real-time-evd"
TAG=""; REPORTS=0
for arg in "$@"; do
  case "$arg" in --reports) REPORTS=1 ;; *) TAG="$arg" ;; esac
done
if [ -z "$TAG" ]; then
  TAG=$(gh release list -R "$REPO" --limit 50 --json tagName -q '.[].tagName' 2>/dev/null | grep '^models-' | sort | tail -1)
fi
[ -n "$TAG" ] || { echo "Nie znalazłem wydania models-* (podaj tag ręcznie)"; exit 1; }
STAMP="${TAG#models-}"
TMP=$(mktemp -d)
FILES=("evd_models_${STAMP}.zip")
[ "$REPORTS" = 1 ] && FILES+=("evd_training_reports_${STAMP}.zip")
for FILE in "${FILES[@]}"; do
  echo "Pobieram $TAG/$FILE"
  if command -v gh >/dev/null; then
    gh release download "$TAG" -R "$REPO" -p "$FILE" -D "$TMP" --clobber
  else
    curl -fL -o "$TMP/$FILE" "https://github.com/$REPO/releases/download/$TAG/$FILE"
  fi
  unzip -oq "$TMP/$FILE" -d .
done
rm -rf "$TMP"
echo "Gotowe. Modele:"
find models -name "*.xml" | sort | sed 's/^/  /'
echo "Sprawdź: python scripts/check_env.py"
