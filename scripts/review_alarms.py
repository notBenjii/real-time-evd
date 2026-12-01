"""Przegląd alarmów bez oglądania całego filmu: zdarzenia alarmowe + arkusz miniatur + alarmy/godzinę.

Dla każdego przebiegu (katalog z frames.jsonl i stats.json) łączy klatki z alarmem w zdarzenia
(przerwa <= gap), z każdego zdarzenia bierze klatkę o najwyższej pewności z ORYGINALNEGO filmu,
rysuje ramki pojazdu i koguta i układa miniatury w arkusz review.jpg. Na filmie bez koguta każde
zdarzenie to fałszywy alarm, więc „zdarzenia na godzinę” mierzy jakość bez ręcznego oznaczania.

  python scripts/review_alarms.py outputs/all_20261201-170000/*
  python scripts/review_alarms.py latest
Wynik: <przebieg>/review.jpg (miniatury z czasem) + tabela w terminalu i review_summary.txt.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402

log = logging.getLogger("review_alarms")
THUMB_W, COLS, MAX_THUMBS = 400, 4, 48


@dataclass
class Event:
    start_s: float
    end_s: float
    peak_s: float
    peak_conf: float
    vehicles: list

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def load_rows(run: Path) -> list[dict]:
    with (run / "frames.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def alarm_events(rows: list[dict], gap_s: float) -> list[Event]:
    """Klatki z alarmem -> zdarzenia; szczyt = klatka z najwyższą pewnością."""
    events: list[Event] = []
    for row in rows:
        if not row["emergency_active"]:
            continue
        t, conf = row["timestamp_s"], max(v["confidence"] for v in row["vehicles"])
        if events and t - events[-1].end_s <= gap_s:
            event = events[-1]
            event.end_s = t
            if conf > event.peak_conf:
                event.peak_s, event.peak_conf, event.vehicles = t, conf, row["vehicles"]
        else:
            events.append(Event(t, t, t, conf, row["vehicles"]))
    return events


def thumbnail(cap: cv2.VideoCapture, event: Event) -> np.ndarray:
    """Klatka szczytu zdarzenia z ramkami (piksele oryginału) i podpisem czasu."""
    cap.set(cv2.CAP_PROP_POS_MSEC, event.peak_s * 1000)
    ok, frame = cap.read()
    if not ok:
        frame = np.zeros((360, 640, 3), np.uint8)
    for v in event.vehicles:
        x0, y0, x1, y1 = (int(c) for c in v["box_2d"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), max(2, frame.shape[0] // 270))
        if v.get("lightbar_box_2d"):
            a, b, c, d = (int(c) for c in v["lightbar_box_2d"])
            cv2.rectangle(frame, (a, b), (c, d), (255, 230, 0), max(2, frame.shape[0] // 360))
    scale = THUMB_W / frame.shape[1]
    thumb = cv2.resize(frame, (THUMB_W, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    minutes, seconds = divmod(event.peak_s, 60)
    label = f"{int(minutes)}:{seconds:05.2f}  {event.duration_s:.1f}s  p={event.peak_conf:.2f}"
    cv2.rectangle(thumb, (0, 0), (THUMB_W, 22), (0, 0, 0), -1)
    cv2.putText(thumb, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return thumb


def contact_sheet(thumbs: list[np.ndarray], title: str) -> np.ndarray:
    """Siatka miniatur z nagłówkiem."""
    h = max(t.shape[0] for t in thumbs)
    rows = (len(thumbs) + COLS - 1) // COLS
    sheet = np.full((40 + rows * h, COLS * THUMB_W, 3), 25, np.uint8)
    cv2.putText(sheet, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, COLS)
        sheet[40 + r * h:40 + r * h + t.shape[0], c * THUMB_W:(c + 1) * THUMB_W] = t
    return sheet


def review(run: Path, gap_s: float) -> dict:
    """Zdarzenia jednego przebiegu + arkusz review.jpg. Zwraca podsumowanie."""
    stats = json.loads((run / "stats.json").read_text(encoding="utf-8"))
    rows = load_rows(run)
    events = alarm_events(rows, gap_s)
    duration_h = (rows[-1]["timestamp_s"] if rows else 0) / 3600
    summary = {"video": Path(stats["video"]).name, "minutes": round(60 * duration_h, 1), "events": len(events),
               "events_per_hour": round(len(events) / duration_h, 1) if duration_h else 0.0,
               "alarm_frames_pct": round(100 * sum(r["emergency_active"] for r in rows) / max(len(rows), 1), 2)}
    if events:
        cap = cv2.VideoCapture(str(resolve_path(stats["video"])))
        shown = sorted(events, key=lambda e: -e.peak_conf)[:MAX_THUMBS]
        thumbs = [thumbnail(cap, e) for e in sorted(shown, key=lambda e: e.start_s)]
        cap.release()
        title = (f"{summary['video']}: {len(events)} zdarzen ({summary['events_per_hour']}/h)"
                 + (f", pokazano {MAX_THUMBS} najpewniejszych" if len(events) > MAX_THUMBS else ""))
        cv2.imwrite(str(run / "review.jpg"), contact_sheet(thumbs, title), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return summary


def latest_runs() -> list[Path]:
    """Przebiegi z najnowszego outputs/all_*/ (scripts/run_all.sh)."""
    newest = max(resolve_path("outputs").glob("all_*"), key=lambda p: p.stat().st_mtime)
    return sorted(p for p in newest.iterdir() if (p / "frames.jsonl").exists())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="katalogi przebiegów albo 'latest'")
    parser.add_argument("--gap-s", type=float, default=2.0, help="alarmy bliżej niż tyle sekund = jedno zdarzenie")
    args = parser.parse_args()
    runs = latest_runs() if args.runs == ["latest"] else [Path(r) for r in args.runs if (Path(r) / "frames.jsonl").exists()]
    lines = [f"{'film':24s} {'minut':>6s} {'zdarzeń':>8s} {'na godz.':>9s} {'% klatek':>9s}"]
    total_events, total_h = 0, 0.0
    for run in runs:
        s = review(run, args.gap_s)
        total_events, total_h = total_events + s["events"], total_h + s["minutes"] / 60
        lines.append(f"{s['video'][:24]:24s} {s['minutes']:6.1f} {s['events']:8d} {s['events_per_hour']:9.1f} "
                     f"{s['alarm_frames_pct']:8.2f}%" + ("   -> " + str(run / "review.jpg") if s["events"] else ""))
    lines.append(f"{'RAZEM':24s} {60 * total_h:6.1f} {total_events:8d} "
                 f"{(total_events / total_h if total_h else 0):9.1f}")
    report = "\n".join(lines)
    log.info(report)
    if runs:
        (runs[0].parent / "review_summary.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
