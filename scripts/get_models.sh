#!/usr/bin/env bash
# Pobiera wytrenowane modele (OpenVINO) z GitHub Releases i rozpakowuje do models/.
# Modele są poza gitem (za duże do historii) – ten skrypt to jedno polecenie dla zespołu i laptopa.
#
# Użycie: bash scripts/get_models.sh                       # najnowsze wydanie models-* (samo wykrywa)
#         bash scripts/get_models.sh models-2026-12-01     # konkretne wydanie
#         bash scripts/get_models.sh --reports             # + raporty treningów (runs/, wykresy, best.pt)
#         bash scripts/get_models.sh --force               # pobierz ponownie, nawet gdy to wydanie już jest
# Najnowsze = ostatnio opublikowane wydanie z tagiem models-* (bez szkiców i pre-release).
# Wymaga: gh (GitHub CLI) albo curl (repo publiczne – wtedy bez logowania).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="notBenjii/real-time-evd"
MARK="models/.release"            # które wydanie jest rozpakowane w models/
TAG=""; REPORTS=0; FORCE=0
for arg in "$@"; do
  case "$arg" in --reports) REPORTS=1 ;; --force) FORCE=1 ;; *) TAG="$arg" ;; esac
done

GH=""
if command -v gh >/dev/null; then GH="gh"
elif [ -x "/c/Program Files/GitHub CLI/gh.exe" ]; then GH="/c/Program Files/GitHub CLI/gh.exe"   # Windows (Git Bash)
fi

latest_tag() {
  # 1) gh (działa też dla prywatnego repo); 2) publiczne API GitHuba przez curl.
  # Oba źródła zwracają wydania od najnowszego – bierzemy pierwsze models-*.
  local tag=""
  if [ -n "$GH" ]; then
    tag=$("$GH" release list -R "$REPO" --limit 50 --exclude-drafts --exclude-pre-releases \
            --json tagName,publishedAt -q 'sort_by(.publishedAt) | reverse | .[].tagName' 2>/dev/null \
          | grep '^models-' | head -1 || true)
  fi
  if [ -z "$tag" ] && command -v curl >/dev/null; then
    tag=$(curl -fsSL "https://api.github.com/repos/$REPO/releases?per_page=50" 2>/dev/null \
          | tr -d '\r' | grep -o '"tag_name": *"models-[^"]*"' | head -1 | sed 's/.*"\(models-[^"]*\)"/\1/' || true)
  fi
  echo "$tag"
}

if [ -z "$TAG" ]; then
  echo "Szukam najnowszego wydania models-* ..."
  TAG=$(latest_tag)
  [ -n "$TAG" ] || { echo "Nie znalazłem wydania models-* (brak internetu? podaj tag ręcznie)"; exit 1; }
fi
echo "Wydanie: $TAG"

if [ "$FORCE" = 0 ] && [ "$REPORTS" = 0 ] && [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$TAG" ]; then
  echo "Modele z $TAG już są w models/ (pobierz ponownie: --force)."
  exit 0
fi

STAMP="${TAG#models-}"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
FILES=("evd_models_${STAMP}.zip")
[ "$REPORTS" = 1 ] && FILES+=("evd_training_reports_${STAMP}.zip")
for FILE in "${FILES[@]}"; do
  echo "Pobieram $TAG/$FILE"
  if [ -n "$GH" ] && "$GH" release download "$TAG" -R "$REPO" -p "$FILE" -D "$TMP" --clobber 2>/dev/null; then :
  else
    curl -fL -o "$TMP/$FILE" "https://github.com/$REPO/releases/download/$TAG/$FILE"
  fi
  unzip -oq "$TMP/$FILE" -d .
done
mkdir -p models && echo "$TAG" > "$MARK"
echo "Gotowe ($TAG). Modele:"
find models -name "*.xml" | sort | sed 's/^/  /'
echo "Sprawdź: python scripts/check_env.py"
