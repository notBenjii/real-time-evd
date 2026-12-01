"""Wizualizacja pakietów Pre-AI do oceny ludzkim okiem (tylko run_standalone --save-debug).

Rysuje na KOPII klatki: mapę 9x16, pas roboczy, ROI dla modelu, tory z etykietami
(Hz, SNR, track_prob, fl/mv [motion-verify], [PAIR]/[WW]/[MF]/[REFL]) i pasek statusu. Parametry: beacon_a.debug.
"""
from __future__ import annotations

import glob
import logging
import os
import queue
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .contracts import GRID_COLS, GRID_ROWS, CandidatePacket, LightTrack

log = logging.getLogger(__name__)

FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_GAP_PX = 6          # odstęp etykiety od ramki i między etykietami
LABEL_PAD_PX = 3          # margines tła etykiety
MIN_TRACK_HALF_PX = 7     # minimalna połowa ramki toru (małe diody i tak widać)
STATUS_BAR_PX = 34        # wysokość paska statusu przy skali 1.0
STATUS_DIM = 0.35         # przyciemnienie tła paska statusu
OUTPUT_PATTERN = "evt*_f*.jpg"
THICK_PER_SCALE = 1.5     # grubość linii względem skali napisów
GRID_LABEL_SCALE = 0.6    # skale napisów względem skali bazowej klatki
TRACK_LABEL_SCALE = 0.55
STATUS_SCALE = 0.7
ROI_LABEL_SCALE = 0.7
BAND_LABEL_SCALE = 0.5
COLOR_MAX = 255.0


@dataclass(slots=True)
class DebugStyle:
    """Parametry rysowania z config.yaml (beacon_a.debug) przeliczone na rozmiar klatki."""

    params: dict[str, Any]
    width: int

    @property
    def base(self) -> float:
        return self.width / self.params["font_scale_ref_width"]

    def font(self, k: float) -> float:
        """Skala napisu danego elementu, nie mniejsza niż czytelne minimum."""
        return max(self.params["min_font_scale"], k * self.base)

    @property
    def thick(self) -> int:
        return max(1, int(round(THICK_PER_SCALE * self.base)))

    def color(self, name: str) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.params["colors"][name])


def _text(img: np.ndarray, txt: str, org: tuple[int, int], scale: float, color: tuple, thick: int = 1) -> None:
    """Napis z czarną obwódką (czytelny na każdym tle)."""
    cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def render_debug_frame(pkt: CandidatePacket, params: dict[str, Any],
                       preai_band: tuple[float, float] | None = None) -> np.ndarray:
    """Kopia klatki z pełną wizualizacją pakietu (oryginał w RAM nietknięty)."""
    vis = pkt.frame_bgr.copy()
    style = DebugStyle(params, vis.shape[1])
    bar_h = int(STATUS_BAR_PX * style.font(1.0)) + 2 * LABEL_GAP_PX
    _draw_grid(vis, pkt.spatial_prob_grid, style)
    if preai_band is not None:
        _draw_band(vis, preai_band, style)
    _draw_roi(vis, pkt.roi_px, style)
    used: list[tuple[int, int, int, int]] = []
    for t in pkt.tracks:
        _draw_track(vis, t, style, used, bar_h)
    _draw_status(vis, pkt, style, bar_h)
    return vis


def _grid_cells(vis: np.ndarray) -> tuple[list[int], list[int]]:
    h, w = vis.shape[:2]
    return ([int(round(c * w / GRID_COLS)) for c in range(GRID_COLS + 1)],
            [int(round(r * h / GRID_ROWS)) for r in range(GRID_ROWS + 1)])


def _draw_grid(vis: np.ndarray, grid: np.ndarray, style: DebugStyle) -> None:
    """Półprzezroczyste komórki (żółty → czerwony) z wartością oraz cienkie linie siatki."""
    xs, ys = _grid_cells(vis)
    a0, a1 = style.params["grid_alpha"]
    cells = [(r, c, float(grid[r, c])) for r, c in zip(*np.nonzero(grid >= style.params["grid_min_value"]))]
    for r, c, p in cells:
        sub = vis[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        color, a = np.array((0.0, COLOR_MAX * (1.0 - p), COLOR_MAX)), a0 + a1 * p   # żółty → czerwony
        np.copyto(sub, (sub * (1.0 - a) + color * a).astype(np.uint8))
    for x in xs:
        cv2.line(vis, (x, 0), (x, vis.shape[0]), style.color("grid"), 1)
    for y in ys:
        cv2.line(vis, (0, y), (vis.shape[1], y), style.color("grid"), 1)
    for r, c, p in cells:
        label = f"{p:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, style.font(GRID_LABEL_SCALE), 1)
        cx, cy = (xs[c] + xs[c + 1]) // 2, (ys[r] + ys[r + 1]) // 2
        _text(vis, label, (cx - tw // 2, cy + th // 2), style.font(GRID_LABEL_SCALE), style.color("text"))


def _draw_band(vis: np.ndarray, band: tuple[float, float], style: DebugStyle) -> None:
    """Pas roboczy Pre-AI (y0..y1)."""
    h, w = vis.shape[:2]
    for yn in band:
        cv2.line(vis, (0, int(yn * h)), (w, int(yn * h)), style.color("band"), 1, cv2.LINE_AA)
    _text(vis, "pre-AI band", (LABEL_GAP_PX, int(band[0] * h) - LABEL_GAP_PX), style.font(BAND_LABEL_SCALE), style.color("band"))


def _draw_roi(vis: np.ndarray, roi_px: tuple[int, int, int, int], style: DebugStyle) -> None:
    """Kwadratowy wycinek, który dostanie model."""
    x1, y1, x2, y2 = roi_px
    cv2.rectangle(vis, (x1, y1), (x2 - 1, y2 - 1), style.color("roi"), 2 * style.thick)
    _text(vis, f"AI ROI {x2 - x1}x{y2 - y1}", (x1 + LABEL_GAP_PX, y2 - 2 * LABEL_GAP_PX),
          style.font(ROI_LABEL_SCALE), style.color("roi"), style.thick)


def _track_label(t: LightTrack, wigwag_r: float) -> str:
    tags = "".join((" [PAIR]" if t.is_paired_lightbar else "", " [WW]" if t.wigwag_corr < wigwag_r else "",
                    " [MF]" if t.is_multi_flash else "", " [REFL]" if t.is_reflection else ""))
    mv = f" fl={t.flash_count} mv={t.motion_verification:.2f}"   # [motion-verify] błyski i mnożnik ruchu
    return f"#{t.track_id} {t.color} {t.hz:.1f}Hz SNR={t.spectral_snr:.1f} p={t.track_prob:.2f}{mv}{tags}"


def _draw_track(vis: np.ndarray, t: LightTrack, style: DebugStyle, used: list, bar_h: int) -> None:
    """Ramka toru (odbicie: szara, przekreślona) i etykieta bez nakładania na inne."""
    h, w = vis.shape[:2]
    x0, y0, x1, y1 = t.bbox_norm
    cx, cy = 0.5 * (x0 + x1) * w, 0.5 * (y0 + y1) * h
    hw = max(MIN_TRACK_HALF_PX, 0.5 * (x1 - x0) * w + LABEL_PAD_PX)
    hh = max(MIN_TRACK_HALF_PX, 0.5 * (y1 - y0) * h + LABEL_PAD_PX)
    p1, p2 = (int(cx - hw), int(cy - hh)), (int(cx + hw), int(cy + hh))
    col = style.color("reflection" if t.is_reflection else t.color)
    cv2.rectangle(vis, p1, p2, col, style.thick)
    if t.is_reflection:
        cv2.line(vis, p1, p2, col, 1)
        cv2.line(vis, (p1[0], p2[1]), (p2[0], p1[1]), col, 1)
    _draw_label(vis, _track_label(t, style.params["wigwag_label_r"]), p1, col, style, used, bar_h)


def _draw_label(vis: np.ndarray, label: str, anchor: tuple[int, int], col: tuple, style: DebugStyle,
                used: list, bar_h: int) -> None:
    """Etykieta nad ramką; przesuwana w górę, dopóki nachodzi na wcześniejsze."""
    fs = style.font(TRACK_LABEL_SCALE)
    (tw, th), _ = cv2.getTextSize(label, FONT, fs, 1)
    lx, ly = min(max(0, anchor[0]), vis.shape[1] - tw - 2), anchor[1] - LABEL_GAP_PX
    while any(lx < ux2 and lx + tw > ux1 and ly - th - LABEL_PAD_PX < uy2 and ly + LABEL_PAD_PX > uy1
              for ux1, uy1, ux2, uy2 in used):
        ly -= th + LABEL_GAP_PX
    ly = max(bar_h + th + LABEL_PAD_PX, ly)
    used.append((lx, ly - th - LABEL_PAD_PX, lx + tw, ly + LABEL_PAD_PX))
    if ly < anchor[1] - LABEL_GAP_PX:
        cv2.line(vis, (lx + LABEL_PAD_PX, ly + LABEL_PAD_PX), anchor, col, 1, cv2.LINE_AA)
    cv2.rectangle(vis, (lx - 2, ly - th - LABEL_PAD_PX), (lx + tw + 2, ly + LABEL_PAD_PX),
                  style.color("label_bg"), -1)
    _text(vis, label, (lx, ly), fs, col)


def _draw_status(vis: np.ndarray, pkt: CandidatePacket, style: DebugStyle, bar_h: int) -> None:
    """Pasek u góry: klatka, czas, zdarzenie, P, dominujący kolor, oświetlenie, ego-motion."""
    top = vis[:bar_h]
    np.copyto(top, (top * STATUS_DIM).astype(np.uint8))
    color, hz = pkt.dominant_color()
    status = (f"frame {pkt.frame_idx} | t={pkt.timestamp_ms} ms | event {pkt.active_event_id} | "
              f"P={pkt.frame_probability:.2f} (em={pkt.emergency_score:.2f} amb={pkt.amber_score:.2f}) | "
              f"dominant: {color} {hz:.1f} Hz | {pkt.light_mode} luma={pkt.mean_luma:.0f} | "
              f"ego=({pkt.ego_dx:+.1f},{pkt.ego_dy:+.1f})")
    _text(vis, status, (2 * LABEL_GAP_PX, bar_h - 2 * LABEL_GAP_PX), style.font(STATUS_SCALE), style.color("text"), style.thick)
    bar = style.color("red" if pkt.frame_probability >= style.params["alert_prob"] else "amber")
    cv2.rectangle(vis, (0, bar_h - LABEL_PAD_PX), (int(vis.shape[1] * pkt.frame_probability), bar_h), bar, -1)


# =========================================================================== #
#  Zapis klatek (osobny wątek)
# =========================================================================== #
@dataclass(slots=True)
class _EventSaveState:
    best: CandidatePacket | None = None
    last_saved: int | None = None
    saved: dict = field(default_factory=dict)        # frame_idx -> ścieżka


class DebugFrameWriter:
    """peaks: szczyt + co N-ta klatka zdarzenia; all: każdy pakiet. Szczyt ma przyrostek _PEAK."""

    def __init__(self, out_dir: str, mode: str, params: dict[str, Any], preai_band: tuple[float, float],
                 on_peak: Any = None) -> None:
        self.out_dir, self.mode, self.params, self.preai_band = out_dir, mode, params, preai_band
        self.on_peak = on_peak                         # callback(event_id, nazwa pliku szczytu)
        self._state: dict[int, _EventSaveState] = {}
        self.saved, self.busy_s = 0, 0.0

    @staticmethod
    def prepare_dir(out_dir: str) -> int:
        """Tworzy folder i usuwa pliki z poprzedniego testu (tylko nasze evt*_f*.jpg)."""
        os.makedirs(out_dir, exist_ok=True)
        old = glob.glob(os.path.join(out_dir, OUTPUT_PATTERN))
        for f in old:
            os.remove(f)
        return len(old)

    def run(self, tap: queue.Queue) -> None:
        """Pętla wątku: pakiety z kolejki aż do None."""
        while (pkt := tap.get()) is not None:
            t0 = time.perf_counter()
            self._handle(pkt)
            self.busy_s += time.perf_counter() - t0
        for eid, st in self._state.items():
            self._finalize(eid, st)

    def _handle(self, pkt: CandidatePacket) -> None:
        eid = pkt.active_event_id
        if eid not in self._state:                    # nowe zdarzenie → poprzednie zamknięte
            for oid, ost in self._state.items():
                self._finalize(oid, ost)
            self._state = {eid: _EventSaveState()}
        st = self._state[eid]
        if st.best is None or pkt.frame_probability > st.best.frame_probability:
            st.best = pkt
        if self.mode == "all" or st.last_saved is None or pkt.frame_idx - st.last_saved >= self.params["every_n_frames"]:
            st.saved[pkt.frame_idx] = self._write(pkt, f"evt{eid:03d}_f{pkt.frame_idx:06d}.jpg")
            st.last_saved = pkt.frame_idx

    def _write(self, pkt: CandidatePacket, name: str) -> str:
        path = os.path.join(self.out_dir, name)
        ok, buf = cv2.imencode(".jpg", render_debug_frame(pkt, self.params, self.preai_band),
                               [cv2.IMWRITE_JPEG_QUALITY, self.params["jpeg_quality"]])
        if ok:
            buf.tofile(path)                           # działa też ze ścieżkami z polskimi znakami
            self.saved += 1
        return path

    def _finalize(self, eid: int, st: _EventSaveState) -> None:
        """Zapisuje (albo oznacza) klatkę szczytową zdarzenia jako *_PEAK.jpg."""
        if st.best is None:
            return
        peak_name = f"evt{eid:03d}_f{st.best.frame_idx:06d}_PEAK.jpg"
        if st.best.frame_idx in st.saved:
            os.replace(st.saved[st.best.frame_idx], os.path.join(self.out_dir, peak_name))
        else:
            self._write(st.best, peak_name)
        if self.on_peak is not None:
            self.on_peak(eid, peak_name)
        st.best = None                                 # zwalnia klatkę z RAM


# =========================================================================== #
#  [debug-video] Film z wizualizacją KAŻDEJ klatki (run_standalone --save-video)
# =========================================================================== #
def write_debug_video(video_path: str, out_path: str, cfg: Any, params: dict[str, Any]) -> int:
    """Osobne przejście po filmie: kaskada Pre-AI + nakładka debug na każdej klatce → .mp4.

    Pakiet budowany jest też poniżej progu (inaczej film miałby dziury). Zwraca liczbę klatek.
    """
    import av                                          # tylko tu – reszta modułu nie zależy od PyAV

    from .pre_ai_pipeline import PreAIPipeline

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0) or cfg.base_fps
        pipe = PreAIPipeline(stream.width, stream.height, fps, cfg)
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*params.get("video_fourcc", "mp4v")),
                             fps, (stream.width, stream.height))
        if not vw.isOpened():
            raise RuntimeError(f"nie mogę otworzyć zapisu wideo: {out_path}")
        try:
            n = _render_frames(container.decode(stream), pipe, vw, params, (cfg.roi_y0, cfg.roi_y1))
        finally:
            vw.release()
    return n


def _render_frames(frames: Any, pipe: Any, vw: cv2.VideoWriter, params: dict[str, Any],
                   band: tuple[float, float]) -> int:
    """Pętla: klatka → process_bgr → pakiet (także P < progu) → render → zapis."""
    n = 0
    for i, frame in enumerate(frames):
        native = frame.to_ndarray(format="bgr24")
        prob = pipe.process_bgr(native, i) or 0.0     # None = odrzucona bramką Etapu 1
        eid = pipe.events.update(i, prob)
        pts = float(frame.time) if frame.time is not None else i / pipe.fps
        vw.write(render_debug_frame(pipe.make_packet(native, i, pts, prob, eid), params, band))
        n += 1
    return n

