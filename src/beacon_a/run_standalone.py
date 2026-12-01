"""
run_standalone.py — narzędzie testowe SAMEGO Pre-AI (zero AI/ML).

    python -m src.beacon_a.run_standalone videos/nagranie.mp4
    python -m src.beacon_a.run_standalone videos/nagranie.mp4 --save-debug outputs/pre_ai_debug
    python -m src.beacon_a.run_standalone videos/nagranie.mp4 --save-debug outputs/pre_ai_debug --debug-mode all
    python -m src.beacon_a.run_standalone videos/nagranie.mp4 --prob-threshold 0.6 --realtime

Rdzeń (`pre_ai_pipeline.py`, `contracts.py`) działa w RAM. Pliki .jpg zapisuje WYŁĄCZNIE
ten skrypt i tylko z flagą --save-debug.
"""
from __future__ import annotations

import argparse
import glob
import os
import queue
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

try:  # python -m src.beacon_a.run_standalone
    from .contracts import CandidatePacket
    from .pre_ai_pipeline import GRID_COLS, GRID_ROWS, PipelineStats, PreAIConfig, PreAISession
except ImportError:  # python run_standalone.py (z folderu src/beacon_a)
    from contracts import CandidatePacket  # type: ignore[no-redef]
    from pre_ai_pipeline import GRID_COLS, GRID_ROWS, PipelineStats, PreAIConfig, PreAISession  # type: ignore[no-redef]


# =========================================================================== #
#  Rejestr zdarzeń (RAM) — zasilany callbackiem on_packet, widzi KAŻDY pakiet
# =========================================================================== #
@dataclass(slots=True)
class EventRecord:
    event_id: int
    start_frame: int
    end_frame: int
    packets: int = 0
    peak_frame: int = -1
    peak_prob: float = -1.0
    color_score: dict = field(default_factory=dict)
    hz_samples: list = field(default_factory=list)
    snr_samples: list = field(default_factory=list)
    paired: bool = False
    reflections: int = 0
    modes: dict = field(default_factory=dict)
    peak_file: str = ""

    def add(self, pkt: CandidatePacket) -> None:
        self.end_frame = pkt.frame_idx
        self.packets += 1
        if pkt.frame_probability > self.peak_prob:
            self.peak_prob, self.peak_frame = pkt.frame_probability, pkt.frame_idx
        self.modes[pkt.light_mode] = self.modes.get(pkt.light_mode, 0) + 1
        top = None
        for t in pkt.tracks:
            if t.is_reflection:
                self.reflections += 1
                continue
            self.color_score[t.color] = self.color_score.get(t.color, 0.0) + t.track_prob
            self.paired |= t.is_paired_lightbar
            if top is None or t.track_prob > top.track_prob:
                top = t
        if top is not None and top.hz > 0:
            self.hz_samples.append((top.color, top.hz))
            self.snr_samples.append(top.spectral_snr)

    @property
    def dominant_color(self) -> str:
        return max(self.color_score, key=self.color_score.__getitem__) if self.color_score else "-"

    @property
    def hz_estimate(self) -> float:
        dom = self.dominant_color
        vals = [hz for c, hz in self.hz_samples if c == dom]
        return statistics.median(vals) if vals else 0.0

    @property
    def snr_estimate(self) -> float:
        return statistics.median(self.snr_samples) if self.snr_samples else 0.0

    @property
    def dominant_mode(self) -> str:
        return max(self.modes, key=self.modes.__getitem__) if self.modes else "-"


class PacketRecorder:
    """Callback `on_packet` dla PreAISession: rejestr zdarzeń + opcjonalny bezstratny tap do zapisu JPG."""

    def __init__(self, tap: queue.Queue | None) -> None:
        self.events: dict[int, EventRecord] = {}
        self.tap = tap

    def __call__(self, pkt: CandidatePacket) -> None:
        rec = self.events.get(pkt.active_event_id)
        if rec is None:
            rec = self.events[pkt.active_event_id] = EventRecord(
                pkt.active_event_id, pkt.frame_idx, pkt.frame_idx)
        rec.add(pkt)
        if self.tap is not None:
            self.tap.put(pkt)          # tryb oceny: producent poczeka na zapis zamiast gubić klatki


# =========================================================================== #
#  Wizualizacja (zawsze na KOPII klatki)
# =========================================================================== #
_TRACK_BGR = {"blue": (255, 140, 0), "red": (40, 40, 255), "amber": (0, 170, 255)}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img: np.ndarray, txt: str, org: tuple[int, int], scale: float, color=(255, 255, 255),
          thick: int = 1) -> None:
    cv2.putText(img, txt, org, _FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, _FONT, scale, color, thick, cv2.LINE_AA)


def render_debug_frame(pkt: CandidatePacket, preai_band: tuple[float, float] | None = None) -> np.ndarray:
    vis = pkt.frame_bgr.copy()                      # oryginał w RAM pozostaje nietknięty
    H, W = vis.shape[:2]
    s = max(0.35, W / 1920.0)
    th = max(1, int(round(1.5 * s)))
    bar_h = int(34 * s) + 8

    # --- siatka 9x16 ---
    xs = [int(round(c * W / GRID_COLS)) for c in range(GRID_COLS + 1)]
    ys = [int(round(r * H / GRID_ROWS)) for r in range(GRID_ROWS + 1)]
    grid = pkt.spatial_prob_grid
    cells = [(r, c, float(grid[r, c])) for r, c in zip(*np.nonzero(grid >= 0.005))]
    for r, c, p in cells:
        sub = vis[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        color = np.array((0.0, 255.0 * (1.0 - p), 255.0))          # żółty → czerwony
        a = 0.20 + 0.40 * p
        np.copyto(sub, (sub * (1.0 - a) + color * a).astype(np.uint8))
    for x in xs:
        cv2.line(vis, (x, 0), (x, H), (190, 190, 190), 1)
    for y in ys:
        cv2.line(vis, (0, y), (W, y), (190, 190, 190), 1)
    for r, c, p in cells:
        label = f"{p:.2f}"
        (tw, tth), _ = cv2.getTextSize(label, _FONT, 0.6 * s, 1)
        cx, cy = (xs[c] + xs[c + 1]) // 2, (ys[r] + ys[r + 1]) // 2
        _text(vis, label, (cx - tw // 2, cy + tth // 2), 0.6 * s)

    # --- pas roboczy Pre-AI ---
    if preai_band is not None:
        for yn in preai_band:
            y = int(yn * H)
            cv2.line(vis, (0, y), (W, y), (255, 255, 0), 1, cv2.LINE_AA)
        _text(vis, "pre-AI band", (6, int(preai_band[0] * H) - 6), max(0.45, 0.5 * s), (255, 255, 0))

    # --- ROI dla zewnętrznego modelu ---
    x1, y1, x2, y2 = pkt.roi_px
    cv2.rectangle(vis, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), max(2, 2 * th))
    _text(vis, f"AI ROI {x2 - x1}x{y2 - y1}", (x1 + 6, y2 - 10), 0.7 * s, (0, 255, 0), th)

    # --- tracki ---
    min_half = max(7, int(10 * s))
    fs = max(0.45, 0.55 * s)
    used: list[tuple[int, int, int, int]] = []
    for t in pkt.tracks:
        bx1, by1, bx2, by2 = t.bbox_norm
        cx, cy = 0.5 * (bx1 + bx2) * W, 0.5 * (by1 + by2) * H
        hw, hh = max(min_half, 0.5 * (bx2 - bx1) * W + 4), max(min_half, 0.5 * (by2 - by1) * H + 4)
        p1, p2 = (int(cx - hw), int(cy - hh)), (int(cx + hw), int(cy + hh))
        col = (150, 150, 150) if t.is_reflection else _TRACK_BGR.get(t.color, (255, 255, 255))
        cv2.rectangle(vis, p1, p2, col, th + (1 if t.track_prob >= 0.5 else 0))
        if t.is_reflection:
            cv2.line(vis, p1, p2, col, 1)
            cv2.line(vis, (p1[0], p2[1]), (p2[0], p1[1]), col, 1)
        tags = "".join((" [PAIR]" if t.is_paired_lightbar else "",
                        " [WW]" if t.wigwag_corr < -0.35 else "",
                        " [MF]" if t.is_multi_flash else "",
                        " [REFL]" if t.is_reflection else ""))
        label = f"#{t.track_id} {t.color} {t.hz:.1f}Hz SNR={t.spectral_snr:.1f} p={t.track_prob:.2f}{tags}"
        (tw, tth), _ = cv2.getTextSize(label, _FONT, fs, 1)
        lx, ly = min(max(0, p1[0]), W - tw - 2), p1[1] - 6
        while any(lx < ux2 and lx + tw > ux1 and ly - tth - 3 < uy2 and ly + 3 > uy1
                  for ux1, uy1, ux2, uy2 in used):
            ly -= tth + 6
        ly = max(bar_h + tth + 4, ly)
        used.append((lx, ly - tth - 3, lx + tw, ly + 3))
        if ly < p1[1] - 6:
            cv2.line(vis, (lx + 4, ly + 3), (p1[0] + 2, p1[1]), col, 1, cv2.LINE_AA)
        cv2.rectangle(vis, (lx - 2, ly - tth - 3), (lx + tw + 2, ly + 4), (20, 20, 20), -1)
        _text(vis, label, (lx, ly), fs, col)

    # --- pasek statusu ---
    top = vis[:bar_h]
    np.copyto(top, (top * 0.35).astype(np.uint8))
    color, hz = pkt.dominant_color()
    status = (f"frame {pkt.frame_idx} | t={pkt.timestamp_ms} ms | event {pkt.active_event_id} | "
              f"P={pkt.frame_probability:.2f} (em={pkt.emergency_score:.2f} amb={pkt.amber_score:.2f}) | "
              f"dominant: {color} {hz:.1f} Hz | {pkt.light_mode} luma={pkt.mean_luma:.0f} | "
              f"ego=({pkt.ego_dx:+.1f},{pkt.ego_dy:+.1f})")
    _text(vis, status, (8, bar_h - 10), 0.7 * s, (255, 255, 255), th)
    pcol = (0, 0, 255) if pkt.frame_probability >= 0.8 else (0, 200, 255)
    cv2.rectangle(vis, (0, bar_h - 4), (int(W * pkt.frame_probability), bar_h), pcol, -1)
    return vis


# =========================================================================== #
#  Zapis klatek debug (osobny wątek)
# =========================================================================== #
@dataclass(slots=True)
class _EventSaveState:
    best: CandidatePacket | None = None
    last_saved: int = -(10 ** 9)
    saved: dict = field(default_factory=dict)


class DebugFrameWriter:
    def __init__(self, out_dir: str, mode: str, events: dict[int, EventRecord],
                 preai_band: tuple[float, float], every_n: int = 5, jpeg_quality: int = 90) -> None:
        self.out_dir, self.mode, self.events = out_dir, mode, events
        self.preai_band, self.every_n, self.q = preai_band, every_n, jpeg_quality
        self._state: dict[int, _EventSaveState] = {}
        self.saved = 0
        self.busy_s = 0.0

    @staticmethod
    def prepare_dir(out_dir: str) -> int:
        """Tworzy folder i usuwa pliki z poprzedniego testu (tylko nasze evt*_f*.jpg)."""
        os.makedirs(out_dir, exist_ok=True)
        old = glob.glob(os.path.join(out_dir, "evt*_f*.jpg"))
        for f in old:
            os.remove(f)
        return len(old)

    def _write(self, pkt: CandidatePacket, name: str) -> str:
        path = os.path.join(self.out_dir, name)
        ok, buf = cv2.imencode(".jpg", render_debug_frame(pkt, self.preai_band),
                               [cv2.IMWRITE_JPEG_QUALITY, self.q])
        if ok:
            buf.tofile(path)
            self.saved += 1
        return path

    def _finalize(self, eid: int, st: _EventSaveState) -> None:
        best = st.best
        if best is None:
            return
        peak_name = f"evt{eid:03d}_f{best.frame_idx:06d}_PEAK.jpg"
        if best.frame_idx in st.saved:
            os.replace(st.saved[best.frame_idx], os.path.join(self.out_dir, peak_name))
        else:
            self._write(best, peak_name)
        if eid in self.events:
            self.events[eid].peak_file = peak_name
        st.best = None

    def run(self, tap: queue.Queue) -> None:
        while True:
            pkt = tap.get()
            if pkt is None:
                break
            t0 = time.perf_counter()
            eid = pkt.active_event_id
            st = self._state.get(eid)
            if st is None:
                for oid, ost in self._state.items():
                    self._finalize(oid, ost)
                self._state.clear()
                st = self._state[eid] = _EventSaveState()
            if st.best is None or pkt.frame_probability > st.best.frame_probability:
                st.best = pkt
            if self.mode == "all" or pkt.frame_idx - st.last_saved >= self.every_n:
                st.saved[pkt.frame_idx] = self._write(pkt, f"evt{eid:03d}_f{pkt.frame_idx:06d}.jpg")
                st.last_saved = pkt.frame_idx
            self.busy_s += time.perf_counter() - t0
        for oid, ost in self._state.items():
            self._finalize(oid, ost)


# =========================================================================== #
#  Main
# =========================================================================== #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pre-AI (kogut) — test samodzielny, zero AI")
    ap.add_argument("video")
    ap.add_argument("--prob-threshold", type=float, default=PreAIConfig().prob_threshold)
    ap.add_argument("--no-ego-motion", action="store_true", help="wyłącz kompensację ruchu kamery")
    ap.add_argument("--realtime", action="store_true", help="dekoduj w tempie nagrania (symulacja kamery)")
    ap.add_argument("--save-debug", metavar="FOLDER", default=None,
                    help="zapisuj oflagowane klatki .jpg z wizualizacją")
    ap.add_argument("--debug-mode", choices=("peaks", "all"), default="peaks",
                    help="peaks: szczyt + co N-ta klatka zdarzenia; all: każdy pakiet")
    ap.add_argument("--debug-every", type=int, default=5)
    ap.add_argument("--verbose", action="store_true", help="loguj każdy pakiet odebrany z sesji")
    return ap.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    cfg = PreAIConfig(prob_threshold=args.prob_threshold, ego_motion=not args.no_ego_motion)

    tap: queue.Queue | None = None
    if args.save_debug:
        removed = DebugFrameWriter.prepare_dir(args.save_debug)
        print(f"[debug] zapis do '{os.path.abspath(args.save_debug)}' (tryb {args.debug_mode}), "
              f"usunięto {removed} starych plików")
        tap = queue.Queue(maxsize=64)
    recorder = PacketRecorder(tap)
    writer = writer_th = None
    if tap is not None:
        writer = DebugFrameWriter(args.save_debug, args.debug_mode, recorder.events,
                                  (cfg.roi_y0, cfg.roi_y1), every_n=max(1, args.debug_every))
        writer_th = threading.Thread(target=writer.run, args=(tap,), name="debug-writer", daemon=True)
        writer_th.start()

    received = 0
    t0 = time.perf_counter()
    session = PreAISession(args.video, cfg, realtime=args.realtime, on_packet=recorder)
    try:
        with session:
            for pkt in session:                    # dokładnie tak, jak w skrypcie zespołu
                received += 1
                if args.verbose:
                    color, hz = pkt.dominant_color()
                    print(f"[evt {pkt.active_event_id:>3}] f={pkt.frame_idx:>6} t={pkt.pts_sec:7.2f}s "
                          f"P={pkt.frame_probability:.2f} {color}@{hz:.1f}Hz "
                          f"{pkt.light_mode} roi={pkt.roi_px}")
    except KeyboardInterrupt:
        print("\n[run] przerwano")
    except RuntimeError as exc:
        print(f"\n[run] {exc}")
    finally:
        if tap is not None:
            tap.put(None)
            writer_th.join()
    total_s = time.perf_counter() - t0

    print_summary(session.stats, session.buffer_stats, received, total_s, writer)
    print_event_table(recorder.events, session.stats.fps or cfg.base_fps, args.save_debug)


def print_summary(p: PipelineStats, buf: dict, received: int, total_s: float,
                  writer: DebugFrameWriter | None) -> None:
    f = max(1, p.frames)
    s2 = max(1, p.stage2_frames)
    modes = ", ".join(f"{k} {100.0 * v / f:.0f}%" for k, v in p.light_mode_frames.items() if v)
    print("\n" + "=" * 78)
    print("PODSUMOWANIE PRE-AI")
    print("=" * 78)
    if p.error:
        print(f"  BŁĄD producenta          : {p.error}")
    print(f"  Wideo natywne / robocze  : {p.native_w}x{p.native_h} → {p.proc_w}x{p.proc_h} "
          f"({'skalowanie w C' if p.scaled else 'bez skalowania'}), {p.fps:.2f} FPS")
    print(f"  history_offset / hold    : {p.history_offset} / {p.hold_frames} klatek")
    print(f"  Klatki                   : {p.frames}")
    print(f"  FPS Pre-AI (producent)   : {p.frames / max(p.wall_s, 1e-9):.1f}")
    print(f"  FPS łączny               : {p.frames / max(total_s, 1e-9):.1f}  [{total_s:.2f} s]")
    print(f"  Śr. dekod+konwersja      : {(p.decode_s + p.convert_s) / f * 1e3:.3f} ms/klatkę")
    print(f"  Śr. czas Etapu 1         : {p.stage1_s / f * 1e3:.3f} ms/klatkę")
    print(f"  Śr. czas Etapu 2         : {p.stage2_s / s2 * 1e3:.3f} ms/klatkę w Etapie 2")
    print(f"  Odrzucone na Etapie 1    : {100.0 * p.stage1_rejected / f:.1f} %")
    print(f"  Oświetlenie              : {modes}  (śr. luma {p.mean_luma_sum / f:.0f})")
    print(f"  Śr. |ego-motion|         : {p.ego_abs_sum / s2:.2f} px/klatkę (w Etapie 2)")
    print(f"  Pakiety / zdarzenia      : {p.packets} / {p.events}")
    print(f"  Bufor: nadpisane         : {buf['overwritten']}")
    print(f"  Bufor: odrzucone przy pop: {buf['discarded']}   pobrane: {buf['popped']} (odebrane {received})")
    if writer is not None:
        print(f"  Debug JPG                : {writer.saved} plików, "
              f"śr. {writer.busy_s / max(1, writer.saved) * 1e3:.1f} ms/plik (render+zapis)")
        print("  (z --save-debug producent czeka na zapis — FPS nie jest miarodajny dla real-time)")


def print_event_table(events: dict[int, EventRecord], fps: float, debug_dir: str | None) -> None:
    print("\nZDARZENIA (event_id)")
    if not events:
        print("  brak — żadna klatka nie przekroczyła prob_threshold")
        return
    hdr = (f"  {'evt':>4} | {'start–koniec':>15} | {'szczyt':>7} | {'czas s':>6} | {'max P':>5} | "
           f"{'kolor':>6} | {'Hz':>5} | {'SNR':>5} | {'belka':>5} | {'odbić':>5} | {'tryb':>5} | "
           f"{'pakiety':>7} | plik szczytowy")
    print(hdr)
    print("  " + "-" * (len(hdr) + 12))
    for eid in sorted(events):
        e = events[eid]
        dur = (e.end_frame - e.start_frame + 1) / fps
        peak_file = e.peak_file or ("(bez --save-debug)" if not debug_dir else "-")
        print(f"  {eid:>4} | {e.start_frame:>7}–{e.end_frame:<7} | {e.peak_frame:>7} | {dur:>6.2f} | "
              f"{e.peak_prob:>5.2f} | {e.dominant_color:>6} | {e.hz_estimate:>5.1f} | "
              f"{e.snr_estimate:>5.1f} | {'tak' if e.paired else '-':>5} | {e.reflections:>5} | "
              f"{e.dominant_mode:>5} | {e.packets:>7} | {peak_file}")
    total = sum((e.end_frame - e.start_frame + 1) for e in events.values()) / fps
    print(f"  Razem: {len(events)} zdarzeń, {total:.1f} s nagrania oflagowane")


if __name__ == "__main__":
    main()
