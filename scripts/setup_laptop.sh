#!/usr/bin/env bash
# Przygotowanie laptopa Intel (Ubuntu) do uruchamiania pipeline'u OFFLINE.
# Internet potrzebny TYLKO podczas tego skryptu.
#
# Użycie: bash scripts/setup_laptop.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. Python 3.12 =="
# Systemowy Python w nowym Ubuntu może być za nowy dla OpenVINO – używamy 3.12 przez uv.
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements-runtime.txt

echo "== 2. Wideo =="
# Dekodowanie i kodowanie H.264 robi PyAV (paczka 'av' ma wbudowane FFmpeg) – systemowy ffmpeg zbędny.

cat <<'EOF'

== 3. Sterowniki GPU / NPU (ręcznie, raz) ==
GPU (Intel Arc / iGPU):
  sudo apt-get install -y intel-opencl-icd libze-intel-gpu1 libze1 clinfo
  sudo usermod -aG render,video "$USER"      # potem wyloguj się i zaloguj
  clinfo | grep "Device Name"                # powinno pokazać grafikę Intel
NPU (Core Ultra):
  Pobierz paczki .deb z https://github.com/intel/linux-npu-driver/releases
  (wersja zgodna z Ubuntu), zainstaluj: sudo dpkg -i *.deb
  sudo usermod -aG render "$USER"; ls /dev/accel/   # powinno być accel0
Sprawdzenie:
  .venv/bin/python scripts/check_env.py          # oczekiwane urządzenia: CPU, GPU, NPU

== 4. Modele i filmy ==
  bash scripts/get_models.sh                     # modele z GitHub Releases (models-*)
  .venv/bin/python scripts/fetch_videos.py       # filmy z videos/links.txt (+ labels/ są w gicie)

== 5. Próba generalna (jedno polecenie, raport do odesłania zespołowi) ==
  bash scripts/demo_check.sh                     # outputs/demo_check_<czas>/report.md
EOF
