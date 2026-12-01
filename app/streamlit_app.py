# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# To jest strona w przeglądarce. Streamlit to narzędzie, które z prostego
# programu w Pythonie robi stronę internetową: każde st.coś(...) to jeden element
# na stronie (tytuł, przycisk, suwak, film, wykres…).
#
# WAŻNE, jak działa Streamlit: po KAŻDYM kliknięciu albo przesunięciu suwaka
# cały ten plik wykonuje się od nowa, od góry do dołu. Dlatego to, co ma
# przetrwać między kliknięciami, trzymamy w st.session_state (pamięć strony)
# albo w @st.cache_resource (pamięć na rzeczy drogie do przygotowania, np. model).
#
# Uruchomienie (z głównego folderu projektu):
#     python -m streamlit run app/streamlit_app.py
# Potem w przeglądarce: http://localhost:8501
#
# Z czym się łączy: src/detect.py (cała analiza filmu), src/vehicles.py (model),
# src/config.py (ustawienia). Wyniki czyta z folderu outputs/.
# =============================================================================

import json                              # odczyt plików wyników (stats.json, frames.jsonl)
import sys                               # dostęp do ustawień samego Pythona
from pathlib import Path                 # wygodna praca ze ścieżkami

# Streamlit uruchamia ten plik z folderu app/. Dopisujemy folder główny projektu
# do miejsc, gdzie Python szuka kodu – inaczej „from src…” poniżej by nie zadziałało.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# „# noqa: E402” to tylko informacja dla narzędzi sprawdzających styl, że import
# celowo stoi niżej (po dopisaniu ścieżki). Nie wpływa na działanie.
import streamlit as st  # noqa: E402

from src.config import load_config, project_path  # noqa: E402
from src.detect import process_video  # noqa: E402
from src.vehicles import VehicleDetector, available_devices, model_exists  # noqa: E402

# Jakie pliki wideo akceptujemy.
VIDEO_TYPES = ["mp4", "mov", "mkv", "avi"]


# Wczytuje model YOLO na wybrane urządzenie. @st.cache_resource = zrób to RAZ
# i zapamiętaj (model ładuje się kilka sekund, a strona odświeża się co kliknięcie).
@st.cache_resource(show_spinner="Ładuję model YOLO…")
def load_detector(device):
    return VehicleDetector(load_config()["vehicles"], device)


# Część strony do wyboru filmu: wgranie pliku albo wybór z folderu videos/.
# Wyjście: ścieżka do filmu albo None („nic”), gdy filmu nie wybrano.
def choose_video():
    videos_dir = project_path("videos")
    uploaded = st.file_uploader("Wgraj film", type=VIDEO_TYPES)          # pole „przeciągnij plik”
    if uploaded is not None:
        # Wgrany plik zapisujemy na dysku (videos/uploads/), bo analiza czyta film z pliku.
        target = videos_dir / "uploads" / uploaded.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(uploaded.getbuffer())
        return target
    # Wszystkie filmy z folderu videos/ (także z podfolderów), posortowane alfabetycznie.
    files = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower()[1:] in VIDEO_TYPES)
    if not files:
        st.info("Wgraj film albo włóż plik do folderu videos/.")
        return None
    # Lista rozwijana; format_func = pokazuj samą nazwę pliku zamiast pełnej ścieżki.
    return st.selectbox("…albo wybierz z folderu videos/", files, format_func=lambda p: p.name)


# Panel ustawień z lewej strony (st.sidebar = boczny pasek).
# Wyjście: model YOLO (albo None, gdy go brak) i co którą klatkę pokazywać podgląd.
def settings(config):
    st.sidebar.header("Ustawienia")
    # Suwak czułości: zmienia min_score TYLKO na czas tej analizy (plik config.yaml zostaje bez zmian).
    config["lights"]["min_score"] = st.sidebar.slider(
        "Czułość świateł (minimalny wynik)", 0.0, 1.0, float(config["lights"]["min_score"]), 0.05)
    # Podgląd każdej klatki spowalniałby analizę – pokazujemy co N-tą.
    preview_every = st.sidebar.slider("Podgląd co N-tą klatkę", 1, 30, 5)
    detector = None
    if model_exists(config["vehicles"]):
        device = st.sidebar.selectbox("Urządzenie dla YOLO", available_devices())
        detector = load_detector(device)
    else:
        st.sidebar.warning("Brak modelu YOLO – alarm tylko na podstawie świateł (scripts/export_model.py).")
    return detector, preview_every


# Uruchamia analizę filmu z paskiem postępu i podglądem na żywo.
# Wyjście: folder z wynikami (outputs/…).
def analyse(video, config, detector, preview_every):
    progress = st.progress(0.0, "Start…")                # pasek postępu (0% na start)
    image = st.empty()                                    # puste miejsce na podgląd – będziemy je podmieniać

    # Ta mała funkcja jest wołana przez src/detect.py po każdej klatce.
    def on_frame(index, total, picture):
        if total:
            progress.progress(min(1.0, (index + 1) / total), f"klatka {index + 1} z {total}")
        if index % preview_every == 0:                    # % = reszta z dzielenia → co N-ta klatka
            image.image(picture, channels="BGR")

    run_dir = process_video(video, config, detector, on_frame)
    progress.progress(1.0, "Gotowe")
    return run_dir


# Pokazuje wyniki jednej analizy: liczby, film z ramkami, wykres i przycisk pobierania.
def show_result(run_dir):
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    # frames.jsonl ma jedną linię JSON na klatkę – czytamy wszystkie linie.
    rows = [json.loads(line) for line in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    st.subheader(f"Wynik: {run_dir.name}")
    left, middle, right = st.columns(3)                   # trzy kolumny obok siebie
    left.metric("Szybkość", f"{stats['fps']} klatek/s")
    middle.metric("Klatki z alarmem", f"{stats['alarm_frames']} z {stats['frames']}")
    first = stats["first_alarm_s"]
    right.metric("Pierwszy alarm", "brak" if first is None else f"{first:.1f} s")
    st.video(str(run_dir / "annotated.mp4"))              # odtwarzacz filmu z ramkami
    # Dla każdej klatki: najwyższa pewność alarmu (0, gdy alarmu nie było) → wykres w czasie.
    confidence = [max((v["confidence"] for v in r["vehicles"]), default=0.0) for r in rows]
    st.line_chart({"pewność alarmu": confidence})
    st.download_button("Pobierz frames.jsonl", (run_dir / "frames.jsonl").read_bytes(), "frames.jsonl")


# Główna funkcja strony – układa wszystko po kolei, od góry do dołu.
def main():
    st.set_page_config(page_title="real-time-evd", page_icon="🚨", layout="wide")
    st.title("Wykrywanie pojazdów uprzywilejowanych")
    config = load_config()
    detector, preview_every = settings(config)
    video = choose_video()
    # Przycisk jest nieaktywny, dopóki nie wybrano filmu. Gdy kliknięty – analizujemy
    # i zapamiętujemy folder wyników w pamięci strony (session_state).
    if st.button("Analizuj", type="primary", disabled=video is None):
        st.session_state["run_dir"] = str(analyse(video, config, detector, preview_every))
    # Wszystkie wcześniejsze analizy (foldery z plikiem stats.json), od najnowszej.
    runs = sorted(project_path(config["output"]["dir"]).glob("*/stats.json"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    if runs:
        st.divider()                                      # pozioma linia
        names = [p.parent for p in runs]
        # Domyślnie pokazujemy właśnie zakończoną analizę (jeśli była), inaczej najnowszą.
        current = Path(st.session_state["run_dir"]) if "run_dir" in st.session_state else names[0]
        index = names.index(current) if current in names else 0
        show_result(st.selectbox("Wyniki poprzednich analiz", names, index=index, format_func=lambda p: p.name))


main()
