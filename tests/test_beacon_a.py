"""Testy części A (Pre-AI, src/beacon_a) – bez modelu OpenVINO/YOLO, klatki syntetyczne w RAM."""
import ast
import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.make_synthetic_video import BEACON_LEFT, BLINKER, draw_frame
from src.beacon_a.blobs import Detection, build_mode_params
from src.beacon_a.contracts import GRID_COLS, GRID_ROWS, CandidatePacket, LightTrack
from src.beacon_a.pre_ai_config import BLUE, DAY, DUSK, RED, PreAIConfig, load_pre_ai_config
from src.beacon_a.pre_ai_pipeline import PreAIPipeline, PreAISession
from src.beacon_a.relations import apply_relations
from src.beacon_a.roi import compute_ai_roi
from src.beacon_a.scene import SceneAnalyzer
from src.beacon_a.track_state import TrackScorer, TrackState
from src.config import load_config
from src.interface.beacon_source import create_beacon_source
from src.interface.pre_ai_source import PreAIBeaconSource, pre_ai_config

FPS = 30.0
W, H = 640, 360
LIGHT_XY = (320, 140)                       # wewnątrz pasa roboczego (y 0.15–0.72)
CFG = load_config()
PRE = PreAIConfig.from_config(CFG)
LOW = CFG["feature_classifier"]["low"]      # poniżej klasyfikator zespołu i tak odrzuca (NO)
MIN_TRACK = CFG["beacon_a"]["min_track_prob"]


# --------------------------------------------------------------------------- generator scen
def _background() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(45 + rng.integers(0, 8, (H, W, 3)), 0, 255).astype(np.uint8)


def _led(img: np.ndarray, xy: tuple[int, int], bgr: tuple[int, int, int], r: int = 6) -> None:
    """Dioda: nasycona poświata + prześwietlony biały rdzeń (Core+Halo)."""
    cv2.circle(img, xy, int(r * 2.6), bgr, -1, cv2.LINE_AA)
    cv2.circle(img, xy, r, (255, 255, 255), -1, cv2.LINE_AA)


def scene(t: float, kind: str, hz: float = 4.0) -> np.ndarray:
    """Jedna klatka sceny testowej w chwili t [s]."""
    img = _background()
    if kind == "strobe" and (t * hz) % 1.0 < 0.5:
        _led(img, LIGHT_XY, (255, 60, 0))
    elif kind == "turn" and (t * 1.5) % 1.0 < 0.5:
        _led(img, LIGHT_XY, (0, 140, 255))
    elif kind == "brake" and t >= 1.0:
        _led(img, LIGHT_XY, (20, 20, 230))
    elif kind == "glare":
        _led(img, LIGHT_XY, (180, 230, 255), r=9)
    return img


def run_source(kind: str, hz: float = 4.0, seconds: float = 3.0) -> list:
    """Kandydaci adaptera zespołu (PreAIBeaconSource) dla każdej klatki sceny."""
    src = PreAIBeaconSource(CFG)
    src.configure(FPS, None)
    out = []
    for i in range(int(seconds * FPS)):
        out.extend(src.get_candidates(scene(i / FPS, kind, hz), i, i / FPS))
    return out


# --------------------------------------------------------------------------- konfiguracja
def test_config_loaded_from_yaml():
    section = CFG["beacon_a"]["pre_ai"]
    assert PRE.prob_threshold == section["output"]["prob_threshold"]
    assert PRE.red_hue == ((0, 10), (170, 180))                 # listy YAML → krotki
    assert PRE.freq_turn_score["amber"] == section["frequency"]["freq_turn_score"]["amber"]
    assert load_pre_ai_config(overrides={"beacon_a.pre_ai.output.prob_threshold": 0.5}).prob_threshold == 0.5


def test_config_rejects_missing_and_unknown_keys():
    section = {g: dict(v) for g, v in CFG["beacon_a"]["pre_ai"].items()}
    del section["output"]["prob_threshold"]
    with pytest.raises(KeyError, match="prob_threshold"):
        PreAIConfig.from_section(section)
    section["output"].update(prob_threshold=0.8, nie_ma_takiego=1)
    with pytest.raises(KeyError, match="nie_ma_takiego"):
        PreAIConfig.from_section(section)


def test_cctv_profile_overrides_only_its_keys():
    cctv = PreAIConfig.from_config(CFG, "cctv")
    prof = CFG["beacon_a"]["profiles"]["cctv"]
    assert cctv.ego_motion is False and cctv.prob_threshold == prof["output"]["prob_threshold"]
    assert cctv.blue_hue == tuple(prof["hue"]["blue_hue"]) and cctv.gate_jump_thr == prof["gate"]["gate_jump_thr"]
    assert cctv.track_window_s == PRE.track_window_s                 # reszta jak w domyślnych
    assert PreAIConfig.from_config(CFG, "none") == PRE


def test_profile_errors_are_clear():
    with pytest.raises(KeyError, match="brak profilu"):
        PreAIConfig.from_config(CFG, "nie_ma")
    bad = {**CFG, "beacon_a": {**CFG["beacon_a"], "profiles": {"x": {"nie_ma_grupy": {"a": 1}}}}}
    with pytest.raises(KeyError, match="nieznana grupa"):
        PreAIConfig.from_config(bad, "x")
    with pytest.raises(KeyError, match="nieznane"):
        PreAIConfig.from_config({**CFG, "beacon_a": {**CFG["beacon_a"], "profiles": {"x": {"gate": {"zly": 1}}}}}, "x")


def test_profile_selected_in_config_reaches_adapter():
    cfg = {**CFG, "beacon_a": {**CFG["beacon_a"], "profile": "cctv"}}
    expected = dataclasses.replace(PreAIConfig.from_config(CFG, "cctv"),
                                   prob_threshold=CFG["beacon_a"]["min_frame_prob"])
    assert pre_ai_config(cfg) == expected


@pytest.mark.parametrize("argv,profile,ego", [
    ([], None, True), (["--profile", "cctv"], "cctv", False),
    (["--profile", "cctv", "--ego-motion"], "cctv", True), (["--no-ego-motion"], None, False),
])
def test_standalone_cli_profile_and_ego(monkeypatch, argv, profile, ego):
    from src.beacon_a import run_standalone
    monkeypatch.setattr("sys.argv", ["run_standalone", "film.mp4", *argv])
    cfg = run_standalone._pre_ai_config(CFG, run_standalone.parse_args())
    assert cfg.ego_motion is ego
    assert cfg.prob_threshold == PreAIConfig.from_config(CFG, profile).prob_threshold


def test_cctv_profile_still_detects_strobe_and_rejects_steady():
    cctv = PreAIConfig.from_config(CFG, "cctv")
    pipe = PreAIPipeline(W, H, FPS, cctv)
    probs = [pipe.process_bgr(scene(i / FPS, "strobe"), i) for i in range(int(2 * FPS))]
    assert max(p for p in probs if p is not None) >= cctv.prob_threshold
    pipe = PreAIPipeline(W, H, FPS, cctv)
    steady = [pipe.process_bgr(scene(i / FPS, kind), i) for kind in ("glare", "brake") for i in range(int(2 * FPS))]
    assert max((p for p in steady if p is not None), default=0.0) < cctv.prob_threshold


def test_loaded_config_is_logged(caplog):
    caplog.set_level("INFO", logger="src.beacon_a.pre_ai_config")
    src = PreAIBeaconSource(CFG)
    src.configure(FPS, None)
    src.get_candidates(scene(0.0, "strobe"), 0, 0.0)          # kaskada startuje przy pierwszej klatce
    text = caplog.text
    assert "config.yaml" in text and f"day > {PRE.luma_day:.0f}" in text
    assert f"track_max_age={PRE.track_max_miss_s:.2f}" in text and f"jump_thr={PRE.gate_jump_thr}" in text


def test_factory_creates_team_adapter():
    assert isinstance(create_beacon_source(CFG), PreAIBeaconSource)


# --------------------------------------------------------------------------- process_bgr
def test_process_bgr_gate_rejects_static_scene():
    pipe = PreAIPipeline(W, H, FPS, PRE)
    assert all(pipe.process_bgr(_background(), i) is None for i in range(10))


def test_process_bgr_keeps_frame_and_checks_size():
    pipe = PreAIPipeline(W, H, FPS, PRE)
    frame = scene(0.0, "strobe")
    before = frame.copy()
    for i in range(int(FPS)):
        pipe.process_bgr(scene(i / FPS, "strobe") if i else frame, i)
    assert np.array_equal(frame, before), "klatka zespołu nie może być modyfikowana"
    with pytest.raises(ValueError):
        pipe.process_bgr(np.zeros((H // 2, W // 2, 3), np.uint8), 99)


def test_process_bgr_scales_wide_frames():
    pipe = PreAIPipeline(1280, 720, FPS, PRE)
    expected_h = int(720 * PRE.proc_width / 1280) // 2 * 2         # proporcjonalnie, parzyście
    assert pipe.scaled and (pipe.proc_w, pipe.proc_h) == (PRE.proc_width, expected_h)
    probs = [pipe.process_bgr(cv2.resize(scene(i / FPS, "strobe"), (1280, 720)), i) for i in range(int(2 * FPS))]
    assert max(p for p in probs if p is not None) >= PRE.prob_threshold


# --------------------------------------------------------------------------- detekcja / odrzucanie
@pytest.mark.parametrize("hz", [3.0, 4.0, 6.0])
def test_detects_strobe(hz):
    cands = [c for c in run_source("strobe", hz) if c.score >= LOW]
    assert cands, f"stroboskop {hz} Hz powinien dać kandydata"
    late = [c.features.frequency_hz for c in cands[-10:] if c.features.frequency_hz]
    assert late and all(0.75 * hz <= f <= 1.25 * hz for f in late)
    assert {c.features.color for c in cands} == {"blue"}
    assert all(c.box.x_min <= LIGHT_XY[0] <= c.box.x_max for c in cands)


@pytest.mark.parametrize("kind", ["turn", "brake", "glare"])
def test_rejects_non_emergency_lights(kind):
    assert run_source(kind) == [], f"{kind}: nie powinien dać kandydatów"


def test_team_synthetic_roof_beacon_found_blinker_ignored():
    src = PreAIBeaconSource(CFG)
    src.configure(FPS, None)
    cands = []
    for i in range(int(5 * FPS)):
        cands.extend(src.get_candidates(draw_frame(i / FPS, 2.0, 5.0), i, i / FPS))
    roof = [c for c in cands if c.box.y_max <= BEACON_LEFT[3] + 10]
    # 3 błyski (min_flashes) przy 4 Hz ≈ 0.5 s + poczekalnia przed YOLO (confirm_s)
    limit = 2.5 + CFG["beacon_a"]["confirm_s"] + 0.1
    assert roof and min(c.frame_id for c in roof) / FPS <= limit, f"kogut najpóźniej {limit - 2:.1f} s po starcie"
    assert not [c for c in cands if c.box.y_min >= BLINKER[1] - 10], "kierunkowskaz nie jest kandydatem"
    assert all(2.0 <= c.features.frequency_hz <= 8.0 for c in roof if c.features.frequency_hz)


# --------------------------------------------------------------------------- ROI i mapa 9x16
def _track(cx: float, cy: float, prob: float = 0.9, reflection: bool = False) -> LightTrack:
    names = {f.name for f in dataclasses.fields(LightTrack)}
    base = {n: 0.0 for n in names}
    base.update(track_id=1, color="blue", category="emergency_high", cx_norm=cx, cy_norm=cy, w_norm=0.01,
                h_norm=0.01, is_multi_flash=False, is_paired_lightbar=False, lightbar_group_id=-1,
                is_reflection=reflection, track_prob=prob, age_frames=30, hits=10, missed_frames=0)
    return LightTrack(**base)


@pytest.mark.parametrize("size,side", [((1920, 1080), 640), ((1280, 720), 640), ((640, 360), 360)])
def test_roi_is_square_inside_frame_and_contains_light(size, side):
    w, h = size
    norm, (x1, y1, x2, y2) = compute_ai_roi((_track(0.95, 0.2),), w, h, PRE)
    assert x2 - x1 == y2 - y1 == side
    assert 0 <= x1 and 0 <= y1 and x2 <= w and y2 <= h
    assert x1 <= 0.95 * w <= x2 and y1 <= 0.2 * h <= y2
    assert norm == (x1 / w, y1 / h, x2 / w, y2 / h)


def test_roi_ignores_reflection_and_extends_down():
    tracks = (_track(0.5, 0.3), _track(0.5, 0.9, prob=1.0, reflection=True))
    _, (x1, y1, x2, y2) = compute_ai_roi(tracks, 1920, 1080, PRE)
    assert y1 <= 0.3 * 1080 <= y2 < 0.9 * 1080, "ROI nie ucieka w odbicie na asfalcie"
    assert (y2 - 0.3 * 1080) > (0.3 * 1080 - y1), "więcej miejsca pod kogutem niż nad nim"


def test_packet_crop_is_view_and_maps_back():
    frame = np.zeros((720, 1280, 3), np.uint8)
    norm, roi_px = compute_ai_roi((_track(0.5, 0.3),), 1280, 720, PRE)
    pkt = CandidatePacket(0, 0.0, frame, 0.9, 0.9, 0.0, 1, norm, roi_px, (), np.zeros((GRID_ROWS, GRID_COLS), np.float32))
    crop = pkt.get_roi_crop()
    assert np.shares_memory(crop, frame) and crop.shape[:2] == (640, 640)
    assert pkt.crop_xyxy_to_frame(0, 0, 10, 10) == (roi_px[0], roi_px[1], roi_px[0] + 10, roi_px[1] + 10)


def test_spatial_grid_marks_light_cell():
    pipe = PreAIPipeline(W, H, FPS, PRE)
    for i in range(int(2 * FPS)):
        pipe.process_bgr(scene(i / FPS, "strobe"), i)
    grid = pipe.tracker.spatial_prob_grid
    assert grid.shape == (GRID_ROWS, GRID_COLS) and grid.dtype == np.float32
    r, c = np.unravel_index(int(np.argmax(grid)), grid.shape)
    assert (r, c) == (int(LIGHT_XY[1] / H * GRID_ROWS), int(LIGHT_XY[0] / W * GRID_COLS))
    assert grid[r, c] > 0.5


# --------------------------------------------------------------------------- PreAISession (RAM)
def test_session_yields_packets_from_video(tmp_path):
    path = tmp_path / "strobe.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(3 * FPS)):
        writer.write(scene(i / FPS, "strobe"))
    writer.release()
    with PreAISession(str(path), dataclasses.replace(PRE, prob_threshold=0.5)) as session:
        packets = list(session)
    assert packets and session.stats.error is None
    p = packets[-1]
    assert p.frame_bgr.shape == (H, W, 3) and p.spatial_prob_grid.shape == (GRID_ROWS, GRID_COLS)
    assert p.active_event_id >= 1 and p.tracks and p.get_roi_crop().shape[0] == p.get_roi_crop().shape[1]


# --------------------------------------------------------------------------- poprawki z analizy klatek
def _state(tid: int, color: int, x: float, y: float, snr: float = 3.0, val: float = 200.0, hz: float = 4.0,
           core: bool = True, phase: float = 0.0) -> TrackState:
    """Tor z gotowymi cechami (bez przechodzenia przez wideo)."""
    t = TrackState(tid, color, Detection(x, y, 8, 8, 200.0, val, core, 0.0), 0, 27, 0.0, 0.0)
    t.series = (np.sin(2 * np.pi * hz * np.arange(27) / FPS + phase) > 0).astype(np.float32)
    t.hz, t.snr, t.rng, t.base_prob, t.hits, t.core_hits = hz, snr, 1.0, 0.6, 20, 20 if core else 0
    return t


def test_ego_deadzone_ignores_small_shift():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 255, (H, W + 40, 3), dtype=np.uint8), (0, 0), 3)
    cfg = dataclasses.replace(PRE, ego_deadzone_px=3.0)   # pomiar na 1/2 rozdzielczości: 1 px ≈ 1–2 px
    scene_a = SceneAnalyzer(H, W, cfg)
    scene_a.observe(np.ascontiguousarray(base[:, 20:20 + W]))
    scene_a.observe(np.ascontiguousarray(base[:, 21:21 + W]))          # drobne drganie < martwej strefy
    assert scene_a.ego_shift() == (0.0, 0.0)
    scene_a.observe(np.ascontiguousarray(base[:, 29:29 + W]))          # 8 px – prawdziwy ruch kamery
    assert abs(scene_a.ego_shift()[0]) >= cfg.ego_deadzone_px


def test_cloudy_day_luma_is_day_mode():
    scene_d = SceneAnalyzer(H, W, PRE)
    for _ in range(30):
        scene_d.observe(np.full((H, W, 3), 132, np.uint8))
    assert PRE.luma_day < 132 and scene_d.mode == DAY


def test_day_mode_relaxes_blue_halo_only():
    modes = build_mode_params(PRE)
    halo_s = lambda mode, c: int(modes[mode].ranges[c][0][0][1])
    assert halo_s(DAY, BLUE) == PRE.day_blue_halo_s_min < halo_s(DAY, RED)
    assert halo_s(DUSK, BLUE) == PRE.halo_s_min


@pytest.mark.parametrize("core,snr,penalized", [(False, 1.0, True), (True, 1.0, False), (False, 3.0, False)])
def test_red_paint_penalty(core, snr, penalized):
    scorer = TrackScorer(FPS, 27, 18, 7, PRE)
    assert scorer._red_paint_like(_state(1, RED, 100, 50, snr=snr, core=core)) is penalized


def test_pair_requires_some_clean_rhythm():
    lo = PRE.pair_min_snr / 2
    weak = [_state(1, RED, 100, 50, snr=lo), _state(2, RED, 130, 50, snr=lo)]
    apply_relations(weak, PRE, W, H)
    assert all(t.group == -1 for t in weak), "dwa tory z płaskim widmem to nie belka"
    clean = [_state(1, RED, 100, 50), _state(2, RED, 130, 50)]
    apply_relations(clean, PRE, W, H)
    assert clean[0].group == clean[1].group != -1


@pytest.mark.parametrize("dy_frac,lower_val,is_refl", [
    (0.20, 120.0, True),     # nisko i ciemniej → odbicie w jezdni
    (0.20, 220.0, False),    # równie jasne → lampa w zderzaku, nie odbicie
    (0.06, 120.0, False),    # za blisko w pionie → nie odbicie
])
def test_reflection_rules(dy_frac, lower_val, is_refl):
    upper = _state(1, BLUE, 300, 40, val=200.0)
    lower = _state(2, BLUE, 300, 40 + dy_frac * H, val=lower_val)
    apply_relations([upper, lower], PRE, W, H)
    assert lower.is_reflection is is_refl and not upper.is_reflection


def _hold_run(scorer: TrackScorer, t: TrackState, probs: list[float], flash_every: int) -> list[float]:
    """[flash-hold] Kolejne klatki: surowy wynik z `probs`, zapalenie co `flash_every` klatek (0 = brak)."""
    out = []
    for i, p in enumerate(probs, 1):
        t.since_flash += 1
        if flash_every and i % flash_every == 0:
            t.flash_total, t.since_flash = t.flash_total + 1, 0
        out.append(scorer._flash_hold(t, p))
    return out


def test_flash_hold_grows_with_each_flash_and_survives_weak_fft_window():
    scorer = TrackScorer(FPS, 27, 18, 7, PRE)
    t = _state(1, BLUE, 100, 50)
    t.motion_verif = 1.0
    armed = _hold_run(scorer, t, [0.45] * 5, 0)[-1]
    weak = _hold_run(scorer, t, [0.05] * 60, 10)          # 2 s słabego FFT, lampa miga 3 Hz
    assert armed == pytest.approx(0.45)
    assert min(weak) >= PRE.fh_arm, "zasłonięta lampa nie może spaść prawie do zera między błyskami"
    assert weak[-1] > weak[9] and max(weak) <= PRE.fh_cap, "każdy błysk podnosi pamięć (do limitu)"


def test_flash_hold_needs_arming_and_stops_with_flashing():
    scorer = TrackScorer(FPS, 27, 18, 7, PRE)
    never = _state(1, BLUE, 100, 50)
    never.motion_verif = 1.0
    assert max(_hold_run(scorer, never, [0.1] * 60, 5)) == pytest.approx(0.1), "bez uzbrojenia nic nie zyskuje"
    t = _state(2, BLUE, 100, 50)
    t.motion_verif = 1.0
    _hold_run(scorer, t, [0.5] * 10, 5)
    stopped = _hold_run(scorer, t, [0.02] * (scorer.hold_gap_frames + 2), 0)
    assert stopped[-1] == pytest.approx(0.02), "lampa przestała migać → pamięć znika"


# --------------------------------------------------------------------------- zasady CONTRIBUTING.md
def test_beacon_a_code_rules():
    """Brak print(), funkcje < 30 linii."""
    problems = []
    for f in sorted(Path("src/beacon_a").glob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.FunctionDef) and n.end_lineno - n.lineno + 1 >= 30:
                problems.append(f"{f.name}:{n.name} ma {n.end_lineno - n.lineno + 1} linii")
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print":
                problems.append(f"{f.name}:{n.lineno} print()")
    assert not problems, problems


# --------------------------------------------------------------------------- [white-flash]
def _white_run(kind: str, seconds: float = 3.0) -> list[float]:
    """Dzień, szare tło: biały prześwietlony błysk 3 Hz albo białe auto przejeżdżające raz."""
    pipe = PreAIPipeline(W, H, FPS, PRE)
    rng = np.random.default_rng(1)
    probs = []
    for i in range(int(seconds * FPS)):
        img = np.clip(130 + rng.integers(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
        if kind == "white_strobe" and (i / FPS * 3.0) % 1.0 < 0.4:
            cv2.circle(img, LIGHT_XY, 5, (255, 255, 255), -1, cv2.LINE_AA)
        elif kind == "white_car":
            x = 20 + 8 * i
            cv2.rectangle(img, (x, 120), (x + 60, 160), (245, 245, 245), -1)
        probs.append(pipe.process_bgr(img, i) or 0.0)
    return probs


def test_white_washed_out_strobe_detected():
    probs = _white_run("white_strobe")
    assert max(probs) >= PRE.prob_threshold, "prześwietlony (biały) kogut 3 Hz powinien przekroczyć próg"


def test_white_passing_car_ignored():
    assert max(_white_run("white_car")) < 0.3, "białe auto przejeżdżające raz to nie kogut"


# --------------------------------------------------------------------------- roof_only (kogut tylko na pojeździe)
@pytest.mark.parametrize("roof_only,rois,expect_any", [
    (True, [(250, 120, 390, 200)], True),     # dach pojazdu z syntetyku → kogut przechodzi
    (True, [(0, 300, 100, 360)], False),      # pojazd gdzie indziej → nic
    (True, [], False),                        # brak wykrytych pojazdów → nic
    (False, [], True),                        # filtr wyłączony → jak dawniej
])
def test_roof_only_keeps_candidates_on_vehicle_roof(roof_only, rois, expect_any):
    from src.types import Box
    cfg = {**CFG, "beacon_a": {**CFG["beacon_a"], "roof_only": roof_only}}
    src = PreAIBeaconSource(cfg)
    src.configure(FPS, None)
    src.set_focus_rois([Box(*r) for r in rois])
    cands = []
    for i in range(int(5 * FPS)):
        cands += src.get_candidates(draw_frame(i / FPS, 2.0, 5.0), i, i / FPS)
    assert bool(cands) is expect_any
    if roof_only and cands:
        assert all(any(Box(*r).contains_point(*c.box.center) for r in rois) for c in cands)


# --------------------------------------------------------------------------- białe błyski tylko w dzień / o zmierzchu
@pytest.mark.parametrize("modes,expect_white", [(["day", "dusk"], False), (["day", "dusk", "night"], True)])
def test_white_flashes_ignored_at_night(modes, expect_white):
    cfg = dataclasses.replace(PRE, white_modes=tuple(modes))
    pipe = PreAIPipeline(W, H, FPS, cfg)
    saw_white = False
    for i in range(int(3 * FPS)):
        frame = np.full((H, W, 3), 15, np.uint8)                       # noc: bardzo ciemno
        if (i / FPS * 4) % 1.0 < 0.5:
            cv2.circle(frame, LIGHT_XY, 8, (255, 255, 255), -1)        # biały błysk 4 Hz (jak reflektor/stroboskop)
        pipe.process_bgr(frame, i)
        saw_white |= any(t.color == 3 for t in pipe.tracker._tracks.values())
    assert pipe.scene.mode == "night"
    assert saw_white is expect_white


def test_roof_only_off_outside_roof_only_modes():
    """W trybie spoza roof_only_modes (np. noc) kaskada pozwala na alarm z samego koguta – filtr nie tnie."""
    cfg = {**CFG, "beacon_a": {**CFG["beacon_a"], "roof_only": True, "roof_only_modes": []}}
    src = PreAIBeaconSource(cfg)
    src.configure(FPS, None)
    src.set_focus_rois([])
    cands = []
    for i in range(int(5 * FPS)):
        cands += src.get_candidates(draw_frame(i / FPS, 2.0, 5.0), i, i / FPS)
    assert cands


# --------------------------------------------------------------------------- reguły kolorów (amber bonus, red w nocy z rytmem)
def _cand(color, x, purity=None, **extra):
    from src.types import BeaconCandidate, BeaconFeatures, Box
    return BeaconCandidate(0, Box.from_center(x, 100, 10, 10), 0.9, 0,
                           BeaconFeatures(flicker_score=purity, color=color, extra=extra))


@pytest.mark.parametrize("cands,mode,kept", [
    ([_cand("amber", 100)], "day", []),                                  # sam pomarańczowy → odpada
    ([_cand("amber", 100), _cand("blue", 150)], "day", ["amber", "blue"]),  # przy niebieskim → zostaje
    ([_cand("amber", 100), _cand("blue", 600)], "day", ["blue"]),        # niebieski daleko → amber odpada
    ([_cand("red", 100, purity=0.1, crest_factor=3.0)], "night", []),    # czerwony w nocy bez rytmu → odpada
    ([_cand("red", 100, purity=0.1, crest_factor=3.0)], "day", ["red"]), # w dzień reguła rytmu nie działa
    ([_cand("red", 100, purity=0.8, crest_factor=3.0)], "night", ["red"]),  # czysty rytm → zostaje
    ([_cand("red", 100, is_multi_flash=True, crest_factor=3.0)], "night", ["red"]),  # wielobłysk → zostaje
    ([_cand("red", 100, wigwag_corr=-0.8, crest_factor=3.0)], "night", ["red"]),     # wig-wag → zostaje
    ([_cand("red", 100, purity=0.8, crest_factor=1.2)], "day", []),      # tylna lampa (świeci stale) → odpada
    ([_cand("blue", 100, crest_factor=1.2)], "day", ["blue"]),           # reguła crest tylko dla czerwonego
])
def test_color_rules(cands, mode, kept):
    src = PreAIBeaconSource(CFG)
    assert [c.features.color for c in src._color_rules(cands, mode, 1000)] == kept


# --------------------------------------------------------------------------- min_flashes (kogut miga rytmicznie, nie 1–2 razy)
@pytest.mark.parametrize("flashes,fft_hz,keep", [
    (2, 0.0, False),   # dwa mrugnięcia bez rytmu (niebo między gałęziami, odblask) → odpada
    (3, 0.0, True),    # trzy błyski → zostaje
    (2, 2.3, False),   # FFT z dwóch błysków to jeszcze nie rytm → odpada
])
def test_min_flashes(flashes, fft_hz, keep):
    track = dataclasses.replace(_track(0.5, 0.3), flash_count=flashes, fft_hz=fft_hz)
    assert PreAIBeaconSource(CFG)._keep(track, 0.1) is keep


def test_stale_track_not_passed():
    """Tor niewidziany dłużej niż max_missed_s ma starą pozycję – ramka byłaby na drodze za autem."""
    src = PreAIBeaconSource(CFG)
    fresh = dataclasses.replace(_track(0.5, 0.3), flash_count=5, missed_frames=0)
    stale = dataclasses.replace(fresh, missed_frames=int(CFG["beacon_a"]["max_missed_s"] * 30) + 3)
    assert src._keep(fresh, 0.1) and not src._keep(stale, 0.1)


# --------------------------------------------------------------------------- poczekalnia przed YOLO (confirm_s)
def test_confirm_queue_drops_short_lived_tracks():
    src = PreAIBeaconSource(CFG)
    wait = CFG["beacon_a"]["confirm_s"]
    c = _cand("blue", 100)
    assert src._confirm([c], 0, 0.0) == []                       # nowy tor czeka
    assert src._confirm([c], 1, wait / 2) == []
    assert src._confirm([c], 2, wait + 0.01) == [c]              # przetrwał poczekalnię → do YOLO
    gap = CFG["beacon_a"]["confirm_gap_frames"]
    assert src._confirm([], 3, wait + 0.05) == []                # zniknął…
    assert src._confirm([c], 4 + gap, wait + 0.2) == []          # …i wrócił po przerwie: czeka od nowa


def test_confirm_queue_only_at_night():
    """W dzień poczekalnia nie opóźnia kandydata (fałszywek już nie ma, a kosztowała czułość)."""
    src = PreAIBeaconSource(CFG)
    c = _cand("blue", 100)
    assert src._confirm([c], 0, 0.0, "day") == [c]
    assert src._confirm([_cand("red", 300)], 0, 0.0, "night") == []


# --------------------------------------------------------------------------- podłoga wyniku na dachu pojazdu (roof_min_score)
def test_roof_score_floor_sends_roof_beacons_to_yolo():
    """Niebieski/czerwony po filtrach Pre-AI na dachu pojazdu: co najmniej UNSURE (do YOLO), a nie NO."""
    from src.types import Box
    floor = 0.35
    src = PreAIBeaconSource({**CFG, "beacon_a": {**CFG["beacon_a"], "roof_min_score": floor}})
    src.set_focus_rois([Box(50, 50, 200, 150)])
    roof_blue, roof_white, off_blue = _cand("blue", 100), _cand("white", 100), _cand("blue", 600)
    low = [dataclasses.replace(c, score=0.1) for c in (roof_blue, roof_white, off_blue)]
    out = src._roof_score(low)
    assert out[0].score == floor                     # niebieski na dachu → UNSURE
    assert out[1].score == 0.1                       # biały (niebo/odblask) bez podłogi
    assert out[2].score == 0.1                       # poza dachem bez podłogi
    assert floor > CFG["feature_classifier"]["low"]
    assert PreAIBeaconSource(CFG)._roof_score(low)[0].score == 0.1 or CFG["beacon_a"]["roof_min_score"] > 0
