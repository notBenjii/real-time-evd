"""Zakładka „Analiza”: wybór filmu, ustawienia, uruchomienie, podgląd w przeglądarce, wyniki.

Zero logiki detekcji – wszystko przez process_video() (ta sama ścieżka co CLI).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

from app.charts import funnel_figure, stages_figure, timeline_figure
from app.runs import Run, list_runs, load_run
from src.api import create_detector
from src.config import PROJECT_ROOT, enabled_models, merge_overrides, resolve_path
from src.pipeline.run_video import process_video

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def available_devices() -> list[str]:
    import openvino as ov
    return [d for d in ov.Core().available_devices if d.split(".")[0] in ("CPU", "GPU", "NPU")] + ["AUTO"]


def render_sidebar(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ustawienia (domyślne z config.yaml). Zwraca (nadpisania configu, ustawienia podglądu)."""
    st.sidebar.header("Ustawienia")
    overrides = render_source(config)
    overrides.update(render_models(config))
    overrides.update(render_cascade(config))
    overrides.update(render_drawing(config, overrides))
    return overrides, render_preview()


SOURCES = {"część A (Pre-AI)": "src.interface.pre_ai_source:PreAIBeaconSource",
           "atrapa części A": "src.interface.mock_beacon:MockBeaconSource"}


def render_source(config: dict[str, Any]) -> dict[str, Any]:
    """Skąd biorą się migające plamy: prawdziwa część A albo atrapa (do testów)."""
    st.sidebar.subheader("Kandydaci (część A)")
    names = list(SOURCES)
    current = next((n for n, s in SOURCES.items() if s == config["beacon"]["source"]), names[0])
    choice = st.sidebar.radio("źródło", names, index=names.index(current), label_visibility="collapsed")
    return {"beacon.source": SOURCES[choice]}


def render_models(config: dict[str, Any]) -> dict[str, Any]:
    """Urządzenie OpenVINO per model; lightbar_model można włączyć, gdy jest plik modelu."""
    st.sidebar.subheader("Modele (OpenVINO)")
    devices, overrides = available_devices(), {}
    for name, m in config["detector"]["models"].items():
        exists = resolve_path(m["model_xml"]).exists()
        enabled = st.sidebar.checkbox(f"{name}", value=m.get("enabled", True) and exists, disabled=not exists,
                                      help=m["model_xml"] if exists else f"brak pliku {m['model_xml']}")
        overrides[f"detector.models.{name}.enabled"] = enabled
        if enabled:
            default = m["device"] if m["device"] in devices else devices[0]
            overrides[f"detector.models.{name}.device"] = st.sidebar.selectbox(
                f"urządzenie: {name}", devices, index=devices.index(default))
    return overrides


def render_cascade(config: dict[str, Any]) -> dict[str, Any]:
    """Progi kaskady i parametry czasowe (sekundy)."""
    st.sidebar.subheader("Kaskada")
    fc, temporal = config["feature_classifier"], config["temporal"]
    low, high = st.sidebar.slider("progi cech: low / high", 0.0, 1.0, (float(fc["low"]), float(fc["high"])), 0.05)
    return {
        "feature_classifier.low": low,
        "feature_classifier.high": high,
        "detector.verify_interval_s": st.sidebar.number_input(
            "verify_interval_s", 0.0, 5.0, float(config["detector"]["verify_interval_s"]), 0.1),
        "temporal.on_delay_s": st.sidebar.number_input("on_delay_s", 0.0, 2.0, float(temporal["on_delay_s"]), 0.05),
        "temporal.off_delay_s": st.sidebar.number_input("off_delay_s", 0.0, 5.0, float(temporal["off_delay_s"]), 0.1),
        "audio.enabled": st.sidebar.checkbox("audio (syrena)", value=False, disabled=True,
                                             help="moduł audio jeszcze nie jest zaimplementowany"),
    }


def render_drawing(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Co rysować na podglądzie i w wideo wynikowym."""
    st.sidebar.subheader("Rysowanie")
    draw = config["output"]["draw"]
    effective = merge_overrides(config, overrides)
    classes = sorted({n for m in enabled_models(effective).values() for n in m["names"].values()})
    return {
        "output.draw.show_classes": st.sidebar.multiselect(
            "widoczne klasy", classes, default=[c for c in draw["show_classes"] if c in classes]),
        "output.draw.show_candidates": st.sidebar.checkbox("kandydaci z części A", value=draw["show_candidates"]),
        "output.draw.show_mask": st.sidebar.checkbox("maska statyczna (OSD, maska auta)", value=draw["show_mask"]),
        "output.draw.explain": st.sidebar.checkbox(
            "pokaż, co system uważa za kogut", value=draw.get("explain", False),
            help="każdy kandydat części A: czerwony = alarm, żółty = odrzucony po weryfikacji (z powodem), "
                 "szary = odrzucony po cechach migania; turkusowe = model kogutów"),
    }


def render_preview() -> dict[str, Any]:
    """Podgląd w przeglądarce albo tryb benchmarku (uczciwy pomiar FPS)."""
    st.sidebar.subheader("Podgląd")
    benchmark = st.sidebar.toggle("tryb benchmarku (bez podglądu)", value=False,
                                  help="oficjalny pomiar FPS – przeglądarka nie spowalnia pipeline'u")
    every = st.sidebar.slider("podgląd co N-tą klatkę", 1, 60, 5, disabled=benchmark)
    return {"benchmark": benchmark, "every": every}


# ---------------------------------------------------------------------------
# Wejście i uruchomienie
# ---------------------------------------------------------------------------
def render_input(config: dict[str, Any]) -> Path | None:
    """Upload MP4 albo plik z videos/."""
    videos_dir = resolve_path(config["paths"]["videos"])
    source = st.radio("Film", ["z katalogu videos/", "wgraj plik"], horizontal=True, label_visibility="collapsed")
    if source == "wgraj plik":
        uploaded = st.file_uploader("Plik wideo", type=[s[1:] for s in VIDEO_SUFFIXES])
        if uploaded is None:
            return None
        target = videos_dir / "uploads" / uploaded.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != uploaded.size:
            target.write_bytes(uploaded.getbuffer())
        return target
    files = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not files:
        st.info(f"Brak filmów w {videos_dir} – wgraj plik albo: python scripts/make_synthetic_video.py")
        return None
    return st.selectbox("Plik", files, format_func=lambda p: str(p.relative_to(videos_dir)))


@st.cache_resource(show_spinner="Kompiluję modele OpenVINO…")
def cached_detector(detector_json: str) -> Any:
    """Detektor kompilowany raz na zestaw ustawień (urządzenia, modele) – kolejne analizy startują od razu."""
    return create_detector({"detector": json.loads(detector_json)})


def run_analysis(video: Path, config: dict[str, Any], overrides: dict[str, Any], preview: dict[str, Any]) -> Path:
    """Uruchamia process_video z paskiem postępu i podglądem; zwraca katalog przebiegu."""
    effective = merge_overrides(config, overrides)
    detector = cached_detector(json.dumps(effective["detector"], sort_keys=True))
    progress, image, status = st.progress(0.0, "Start…"), st.empty(), st.empty()
    last_update = [0.0]

    def on_frame(frame_id: int, total: int, annotated, result) -> None:
        now = time.perf_counter()
        if now - last_update[0] > 0.2:                     # pasek nie częściej niż 5x/s
            last_update[0] = now
            progress.progress(min(1.0, (frame_id + 1) / total) if total else 0.0,
                              f"klatka {frame_id + 1}/{total or '?'}  •  t={result.timestamp_s:.2f} s")
        if not preview["benchmark"] and annotated is not None and frame_id % preview["every"] == 0:
            image.image(annotated, channels="BGR", width="stretch")

    summary = process_video(video, config, overrides=overrides, detector=detector, on_frame=on_frame,
                            annotate_preview=not preview["benchmark"],
                            mode="benchmark" if preview["benchmark"] else "preview")
    progress.progress(1.0, "Gotowe")
    status.success(f"Gotowe: {summary.stats['frames']} klatek, {summary.stats['fps_pipeline']} FPS")
    return summary.output_dir


def open_live_window(video: Path, overrides: dict[str, Any]) -> None:
    """Tryb live (okno OpenCV) w osobnym procesie na tym komputerze."""
    cmd = [sys.executable, "-m", "src.pipeline.run_video", str(video), "--mode", "live"]
    for key, value in overrides.items():
        if key.endswith(".device"):
            cmd += ["--device", f"{key.split('.')[2]}={value}"]
    subprocess.Popen(cmd, cwd=PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Wyniki
# ---------------------------------------------------------------------------
def render_kpi(run: Run) -> None:
    stats = run.stats
    cols = st.columns(4)
    cols[0].metric("FPS pipeline'u", f"{stats['fps_pipeline']:.1f}", help=f"tryb: {stats.get('mode', '?')}")
    cols[1].metric("Klatki z alarmem", f"{int(run.frames['emergency_active'].sum())} / {len(run.frames)}")
    if run.kpi:
        tta = run.kpi.time_to_alarm_ms
        cols[2].metric("Czas do alarmu", "—" if tta is None else f"{tta:.0f} ms")
        cols[3].metric("F1 (klatki)", f"{run.kpi.f1:.3f}",
                       help=f"precyzja {run.kpi.precision:.3f}, czułość {run.kpi.recall:.3f}, "
                            f"fałszywe alarmy {100 * run.kpi.false_alarm_rate:.1f}% klatek bez koguta")
    else:
        cols[2].metric("Czas do alarmu", "—", help="brak oznaczeń: labels/<film>.json")
        cols[3].metric("F1 (klatki)", "—", help="brak oznaczeń: labels/<film>.json")


def render_results(run: Run) -> None:
    """Wszystko o jednym przebiegu: KPI, wideo, wykresy, lejek, czasy, pobieranie."""
    stats = run.stats
    st.subheader(f"Wynik: {run.dir.name}")
    for warning in stats.get("warnings", []):
        st.warning(warning)
    render_kpi(run)
    left, right = st.columns([3, 2])
    with left:
        if run.video:
            st.video(str(run.video))
        else:
            st.info("Przebieg bez zapisu wideo.")
    with right:
        st.caption(f"{stats.get('source_resolution')} → robocza {stats.get('work_resolution')} • "
                   f"dekoder {stats.get('decoder')} • koder {stats.get('video_codec')}")
        st.json({"modele": stats.get("models"), "część A": stats.get("beacon_source")}, expanded=False)
        mask = run.dir / "static_mask.png"
        if mask.exists():
            st.image(str(mask), caption="maska statyczna (białe = pomijane)", width="stretch")
    st.plotly_chart(timeline_figure(run.frames, run.labels), width="stretch", theme="streamlit")
    c1, c2 = st.columns(2)
    c1.plotly_chart(funnel_figure(stats.get("funnel", {})), width="stretch", theme="streamlit")
    c2.plotly_chart(stages_figure(stats.get("stage_ms_per_frame", {})), width="stretch", theme="streamlit")
    render_downloads(run)


def render_downloads(run: Run) -> None:
    with st.expander("Tabela klatek i pobieranie"):
        st.dataframe(run.frames, width="stretch", height=240)
        c1, c2, c3 = st.columns(3)
        c1.download_button("frames.jsonl", (run.dir / "frames.jsonl").read_bytes(), "frames.jsonl")
        c2.download_button("stats.json", (run.dir / "stats.json").read_bytes(), "stats.json")
        if run.video:
            c3.download_button("annotated.mp4", run.video.read_bytes(), f"{run.dir.name}.mp4")


# ---------------------------------------------------------------------------
# Zakładka
# ---------------------------------------------------------------------------
def render_analysis(config: dict[str, Any]) -> None:
    overrides, preview = render_sidebar(config)
    video = render_input(config)
    c1, c2 = st.columns([1, 1])
    start = c1.button("Analizuj", type="primary", disabled=video is None, width="stretch")
    if c2.button("Otwórz podgląd na żywo (okno)", disabled=video is None, width="stretch",
                 help="tryb live w osobnym procesie: okno na tym komputerze, spacja = pauza, q = wyjście"):
        open_live_window(video, overrides)
        st.toast("Otwieram okno podglądu…")
    if start:
        st.session_state["run_dir"] = str(run_analysis(video, config, overrides, preview))
    render_previous(config)


def render_previous(config: dict[str, Any]) -> None:
    """Wyniki: bieżący przebieg albo wybrany z outputs/ (bez ponownego liczenia)."""
    runs = list_runs(config["output"]["dir"])
    if not runs:
        return
    current = st.session_state.get("run_dir")
    names = [str(r) for r in runs]
    index = names.index(current) if current in names else 0
    st.divider()
    chosen = st.selectbox("Przebieg (outputs/)", runs, index=index, format_func=lambda p: p.name)
    render_results(load_run(chosen))
