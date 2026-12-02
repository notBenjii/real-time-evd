"""Zakładki „Analiza” i „Wyniki”: wybór nagrania, ustawienia, uruchomienie, podgląd, wyniki.

Zero logiki detekcji – wszystko przez process_video() (ta sama ścieżka co CLI).
Wygląd: app/theme.py + motyw w .streamlit/config.toml; ikony wyłącznie Material Symbols.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import streamlit as st

from app import theme
from app.charts import funnel_figure, stages_figure, timeline_figure
from app.runs import Run, list_runs, load_run
from src.api import create_detector
from src.config import PROJECT_ROOT, enabled_models, merge_overrides, resolve_path
from src.pipeline.run_video import process_video

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi")
CHART_CONFIG = {"displayModeBar": False, "displaylogo": False}   # bez paska narzędzi Plotly
SOURCES = {"Część A (Pre-AI)": "src.interface.pre_ai_source:PreAIBeaconSource",
           "Atrapa części A (testy)": "src.interface.mock_beacon:MockBeaconSource"}
MODEL_LABELS = {"vehicle_model": "Pojazdy z kogutem", "lightbar_model": "Koguty (wycinki)",
                "car_model": "Pojazdy ogólne (COCO)"}


# ---------------------------------------------------------------------------
# Panel boczny – ustawienia
# ---------------------------------------------------------------------------
def available_devices() -> list[str]:
    import openvino as ov
    return [d for d in ov.Core().available_devices if d.split(".")[0] in ("CPU", "GPU", "NPU")] + ["AUTO"]


def render_sidebar(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ustawienia (domyślne z config.yaml). Zwraca (nadpisania configu, ustawienia podglądu)."""
    st.sidebar.markdown("#### :material/tune: Ustawienia")
    st.sidebar.caption("Wartości domyślne pochodzą z config.yaml i dotyczą tylko tej sesji.")
    overrides = render_source(config)
    overrides.update(render_models(config))
    overrides.update(render_cascade(config))
    overrides.update(render_drawing(config, overrides))
    return overrides, render_preview()


def render_source(config: dict[str, Any]) -> dict[str, Any]:
    """Skąd biorą się migające plamy: prawdziwa część A albo atrapa (do testów)."""
    theme.sidebar_section("Źródło kandydatów")
    names = list(SOURCES)
    current = next((n for n, s in SOURCES.items() if s == config["beacon"]["source"]), names[0])
    choice = st.sidebar.radio("Źródło kandydatów", names, index=names.index(current), label_visibility="collapsed")
    return {"beacon.source": SOURCES[choice]}


def render_models(config: dict[str, Any]) -> dict[str, Any]:
    """Urządzenie OpenVINO per model; model bez pliku jest wyłączony."""
    theme.sidebar_section("Modele i urządzenia")
    devices, overrides = available_devices(), {}
    for name, m in config["detector"]["models"].items():
        exists = resolve_path(m["model_xml"]).exists()
        label = MODEL_LABELS.get(name, name)
        enabled = st.sidebar.toggle(label, value=m.get("enabled", True) and exists, disabled=not exists,
                                    help=f"{name}: {m['model_xml']}" if exists else f"Brak pliku {m['model_xml']}")
        overrides[f"detector.models.{name}.enabled"] = enabled
        if enabled:
            default = m["device"] if m["device"] in devices else devices[0]
            overrides[f"detector.models.{name}.device"] = st.sidebar.selectbox(
                f"Urządzenie – {label}", devices, index=devices.index(default), label_visibility="collapsed")
    return overrides


def render_cascade(config: dict[str, Any]) -> dict[str, Any]:
    """Progi kaskady i parametry czasowe (sekundy)."""
    theme.sidebar_section("Kaskada decyzyjna")
    fc, temporal = config["feature_classifier"], config["temporal"]
    low, high = st.sidebar.slider("Progi cech (odrzuć / pewny kogut)", 0.0, 1.0,
                                  (float(fc["low"]), float(fc["high"])), 0.05,
                                  help="feature_classifier.low / high: poniżej dolnego kandydat odpada "
                                       "bez sieci, od górnego – alarm z weryfikacją pojazdu")
    return {
        "feature_classifier.low": low,
        "feature_classifier.high": high,
        "temporal.on_delay_s": st.sidebar.number_input(
            "Opóźnienie włączenia alarmu [s]", 0.0, 2.0, float(temporal["on_delay_s"]), 0.05,
            help="temporal.on_delay_s – krócej = szybszy alarm (TTAL), dłużej = mniej fałszywych"),
        "temporal.off_delay_s": st.sidebar.number_input(
            "Podtrzymanie alarmu [s]", 0.0, 5.0, float(temporal["off_delay_s"]), 0.1,
            help="temporal.off_delay_s – przerwy między błyskami nie gaszą alarmu"),
        "detector.verify_interval_s": st.sidebar.number_input(
            "Ważność weryfikacji pojazdu [s]", 0.0, 5.0, float(config["detector"]["verify_interval_s"]), 0.1,
            help="detector.verify_interval_s – jak długo wynik YOLO dla danego koguta jest aktualny"),
    }


def render_drawing(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Co rysować na podglądzie i w wideo wynikowym."""
    theme.sidebar_section("Wizualizacja")
    draw = config["output"]["draw"]
    effective = merge_overrides(config, overrides)
    classes = sorted({n for m in enabled_models(effective).values() for n in m["names"].values()})
    return {
        "output.draw.show_classes": st.sidebar.multiselect(
            "Widoczne klasy detektora", classes, default=[c for c in draw["show_classes"] if c in classes]),
        "output.draw.show_candidates": st.sidebar.toggle("Kandydaci z części A", value=draw["show_candidates"]),
        "output.draw.show_mask": st.sidebar.toggle("Maska statyczna (OSD, maska auta)", value=draw["show_mask"]),
        "output.draw.explain": st.sidebar.toggle(
            "Wyjaśnienia decyzji", value=draw.get("explain", False),
            help="Każdy kandydat z werdyktem: czerwony – alarm, żółty – odrzucony po weryfikacji (z powodem), "
                 "szary – odrzucony po cechach migania"),
    }


def render_preview() -> dict[str, Any]:
    """Podgląd w przeglądarce albo tryb pomiaru (uczciwy FPS)."""
    theme.sidebar_section("Podgląd")
    benchmark = st.sidebar.toggle("Tryb pomiaru FPS", value=False,
                                  help="Bez podglądu w przeglądarce – oficjalny pomiar szybkości")
    every = st.sidebar.slider("Odświeżanie podglądu (co N klatek)", 1, 60, 5, disabled=benchmark)
    return {"benchmark": benchmark, "every": every}


# ---------------------------------------------------------------------------
# Zakładka „Analiza”
# ---------------------------------------------------------------------------
def render_input(config: dict[str, Any]) -> Path | None:
    """Nagranie z katalogu videos/ albo wgrane z dysku."""
    videos_dir = resolve_path(config["paths"]["videos"])
    with st.container(border=True):
        st.markdown("**:material/movie: Nagranie**")
        source = st.segmented_control("Źródło nagrania", ["Z katalogu videos/", "Wgraj plik"],
                                      default="Z katalogu videos/", label_visibility="collapsed")
        if source == "Wgraj plik":
            return _uploaded(videos_dir)
        files = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
        if not files:
            st.caption(f"Brak nagrań w {videos_dir}. Wgraj plik albo dodaj nagrania do katalogu.")
            return None
        return st.selectbox("Plik", files, format_func=lambda p: str(p.relative_to(videos_dir)))


def _uploaded(videos_dir: Path) -> Path | None:
    uploaded = st.file_uploader("Plik wideo", type=[s[1:] for s in VIDEO_SUFFIXES])
    if uploaded is None:
        return None
    target = videos_dir / "uploads" / uploaded.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != uploaded.size:
        target.write_bytes(uploaded.getbuffer())
    return target


@st.cache_resource(show_spinner="Przygotowuję modele OpenVINO…")
def cached_detector(detector_json: str) -> Any:
    """Detektor kompilowany raz na zestaw ustawień (urządzenia, modele) – kolejne analizy startują od razu."""
    return create_detector({"detector": json.loads(detector_json)})


@st.cache_resource
def detector_lock(detector_json: str) -> threading.Lock:
    """Blokada do detektora z cached_detector (ten sam klucz): wspólny detektor obsługuje jedną analizę naraz.

    Każda sesja przeglądarki dostaje TEN SAM obiekt detektora, a jego kolejki żądań OpenVINO trzymają
    wyniki pod numerami zadań 0..n – dwie analizy naraz kasowały sobie wyniki (KeyError: 0).
    """
    return threading.Lock()


@contextmanager
def exclusive(lock: threading.Lock, on_wait: Callable[[], Any]) -> Iterator[None]:
    """Trzyma blokadę przez całą analizę; gdy jest zajęta, woła on_wait() (komunikat) i czeka na swoją kolej."""
    if not lock.acquire(blocking=False):
        on_wait()
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


def run_analysis(video: Path, config: dict[str, Any], overrides: dict[str, Any], preview: dict[str, Any]) -> Path:
    """Uruchamia process_video z paskiem postępu i podglądem; zwraca katalog przebiegu."""
    effective = merge_overrides(config, overrides)
    key = json.dumps(effective["detector"], sort_keys=True)
    detector = cached_detector(key)
    waiting = st.empty()
    with exclusive(detector_lock(key), lambda: waiting.info(
            "Trwa inna analiza na tych samych modelach – ta ruszy, gdy tamta się skończy.",
            icon=":material/hourglass_top:")):
        waiting.empty()
        return _run_locked(video, config, overrides, preview, detector)


def _run_locked(video: Path, config: dict[str, Any], overrides: dict[str, Any], preview: dict[str, Any],
                detector: Any) -> Path:
    """Właściwa analiza – wywoływana tylko z blokadą detektora (run_analysis)."""
    with st.container(border=True):
        st.markdown("**:material/monitoring: Przetwarzanie**")
        progress = st.progress(0.0, "Uruchamianie")
        image = st.columns([3, 2])[0].empty()             # podgląd w szerokości wideo z wyników
    last_update = [0.0]

    def on_frame(frame_id: int, total: int, annotated, result) -> None:
        now = time.perf_counter()
        if now - last_update[0] > 0.2:                     # pasek nie częściej niż 5x/s
            last_update[0] = now
            progress.progress(min(1.0, (frame_id + 1) / total) if total else 0.0,
                              f"Klatka {frame_id + 1} z {total or '?'} · {result.timestamp_s:.1f} s nagrania")
        if not preview["benchmark"] and annotated is not None and frame_id % preview["every"] == 0:
            image.image(annotated, channels="BGR", width="stretch")

    summary = process_video(video, config, overrides=overrides, detector=detector, on_frame=on_frame,
                            annotate_preview=not preview["benchmark"],
                            mode="benchmark" if preview["benchmark"] else "preview")
    progress.progress(1.0, "Zakończono")
    st.success(f"Gotowe: {summary.stats['frames']} klatek, {summary.stats['fps_pipeline']} FPS",
               icon=":material/check_circle:")
    return summary.output_dir


def open_live_window(video: Path, overrides: dict[str, Any]) -> None:
    """Tryb live (okno OpenCV) w osobnym procesie na tym komputerze."""
    cmd = [sys.executable, "-m", "src.pipeline.run_video", str(video), "--mode", "live"]
    for key, value in overrides.items():
        if key.endswith(".device"):
            cmd += ["--device", f"{key.split('.')[2]}={value}"]
    subprocess.Popen(cmd, cwd=PROJECT_ROOT)


def render_actions(video: Path | None, overrides: dict[str, Any]) -> bool:
    """Akcja główna (Analizuj) i drugorzędna (okno podglądu). Zwraca, czy uruchomić analizę."""
    c1, c2, _ = st.columns([1, 1, 2])
    start = c1.button("Analizuj", type="primary", icon=":material/play_arrow:", disabled=video is None,
                      width="stretch")
    if c2.button("Podgląd na żywo", type="secondary", icon=":material/open_in_new:", disabled=video is None,
                 width="stretch", help="Okno na tym komputerze: spacja – pauza, q – zamknięcie"):
        open_live_window(video, overrides)
        st.toast("Otwieram okno podglądu", icon=":material/open_in_new:")
    return start


def render_analysis(config: dict[str, Any]) -> None:
    overrides, preview = render_sidebar(config)
    video = render_input(config)
    if render_actions(video, overrides):
        st.session_state["run_dir"] = str(run_analysis(video, config, overrides, preview))
    if st.session_state.get("run_dir"):
        render_results(load_run(Path(st.session_state["run_dir"])), "analysis")


# ---------------------------------------------------------------------------
# Zakładka „Wyniki” – wcześniejsze przebiegi bez ponownego liczenia
# ---------------------------------------------------------------------------
def render_history(config: dict[str, Any]) -> None:
    runs = list_runs(config["output"]["dir"])
    if not runs:
        theme.empty_state("folder_open", "Brak zapisanych przebiegów",
                          "Uruchom analizę w zakładce Analiza – wynik pojawi się tutaj.")
        return
    chosen = st.selectbox("Przebieg", runs, format_func=lambda p: p.name, key="history_run")
    render_results(load_run(chosen), "history")


# ---------------------------------------------------------------------------
# Wyniki jednego przebiegu
# ---------------------------------------------------------------------------
def render_kpi(run: Run) -> None:
    stats = run.stats
    cols = st.columns(4)
    cols[0].metric("FPS pipeline'u", f"{stats['fps_pipeline']:.1f}", border=True,
                   help=f"Od dekodowania do zapisu klatki · tryb: {stats.get('mode', '?')}")
    alarms = int(run.frames["emergency_active"].sum())
    cols[1].metric("Klatki z alarmem", f"{alarms} / {len(run.frames)}", border=True)
    if run.kpi:
        tta = run.kpi.time_to_alarm_ms
        cols[2].metric("Czas do alarmu", "–" if tta is None else f"{tta:.0f} ms", border=True,
                       help="Od pierwszego błysku do pierwszego alarmu (czas nagrania)")
        cols[3].metric("F1 (klatki)", f"{run.kpi.f1:.3f}", border=True,
                       help=f"Precyzja {run.kpi.precision:.3f}, czułość {run.kpi.recall:.3f}, "
                            f"fałszywe alarmy {100 * run.kpi.false_alarm_rate:.1f}% klatek bez koguta")
    else:
        hint = "Wymaga oznaczeń nagrania: labels/<film>.json"
        cols[2].metric("Czas do alarmu", "–", border=True, help=hint)
        cols[3].metric("F1 (klatki)", "–", border=True, help=hint)


def render_details(run: Run) -> None:
    stats = run.stats
    with st.container(border=True):
        st.markdown("**:material/info: Szczegóły przebiegu**")
        models = stats.get("models") or {}
        theme.key_values({
            "Nagranie": Path(stats.get("video", "")).name,
            "Rozdzielczość": " x ".join(map(str, stats.get("source_resolution") or [])),
            "Robocza": " x ".join(map(str, stats.get("work_resolution") or [])),
            "Klatki": stats.get("frames"),
            "Dekoder": stats.get("decoder"),
            "Koder wideo": stats.get("video_codec"),
            "Część A": (stats.get("beacon_source") or "").split(":")[-1],
            **{MODEL_LABELS.get(n, n): m.get("device") for n, m in models.items()},
        })
        render_mask(run.dir / "static_mask.png")


def render_mask(path: Path) -> None:
    """Maska statyczna jako obraz tylko wtedy, gdy coś maskuje – pusta czarna klatka nic nie mówi."""
    if not path.exists():
        return
    import cv2
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or not mask.any():
        st.caption("Maska statyczna: brak obszarów pomijanych.")
        return
    import numpy as np
    view = np.empty((*mask.shape, 3), np.uint8)
    view[:] = (241, 245, 249)                              # kadr: jasna powierzchnia (#F1F5F9)
    view[mask > 0] = (148, 163, 184)                       # pomijane: łupkowa szarość (#94A3B8)
    st.image(view, caption=f"Maska statyczna – szare obszary są pomijane ({100 * (mask > 0).mean():.0f}% kadru)",
             width="stretch")


def render_results(run: Run, key: str) -> None:
    """Wszystko o jednym przebiegu: KPI, wideo, wykresy, lejek, czasy, pobieranie.

    `key` – prefiks kluczy elementów: ten sam przebieg może być widoczny w obu zakładkach naraz.
    """
    stats = run.stats
    st.markdown("#### Wynik analizy")
    st.caption(f"{Path(stats.get('video', '')).name} · przebieg {run.dir.name}")
    for warning in stats.get("warnings", []):
        st.warning(warning, icon=":material/warning:")
    render_kpi(run)
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        if run.video:
            st.video(str(run.video))
        else:
            st.caption("Przebieg bez zapisu wideo (tryb pomiaru albo --no-video).")
    with right:
        render_details(run)
    with st.container(border=True):
        st.plotly_chart(timeline_figure(run.frames, run.labels), width="stretch", theme="streamlit", config=CHART_CONFIG,
                        key=f"{key}_timeline")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.plotly_chart(funnel_figure(stats.get("funnel", {})), width="stretch", theme="streamlit", config=CHART_CONFIG,
                        key=f"{key}_funnel")
    with c2, st.container(border=True):
        st.plotly_chart(stages_figure(stats.get("stage_ms_per_frame", {})), width="stretch", theme="streamlit", config=CHART_CONFIG,
                        key=f"{key}_stages")
    render_downloads(run, key)


def render_downloads(run: Run, key: str) -> None:
    with st.expander("Dane klatek i pobieranie", icon=":material/download:"):
        st.dataframe(run.frames, width="stretch", height=240, key=f"{key}_frames")
        c1, c2, c3, _ = st.columns([1, 1, 1, 1])
        c1.download_button("frames.jsonl", (run.dir / "frames.jsonl").read_bytes(), "frames.jsonl",
                           icon=":material/data_object:", width="stretch", key=f"{key}_dl_jsonl")
        c2.download_button("stats.json", (run.dir / "stats.json").read_bytes(), "stats.json",
                           icon=":material/query_stats:", width="stretch", key=f"{key}_dl_stats")
        if run.video:
            c3.download_button("Wideo z adnotacjami", run.video.read_bytes(), f"{run.dir.name}.mp4",
                               icon=":material/movie:", width="stretch", key=f"{key}_dl_video")
