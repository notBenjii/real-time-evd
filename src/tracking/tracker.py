"""Prosty tracker IoU: nadaje stały `track_id` obiektom (kandydatom lub pojazdom) między klatkami.

Działa na dowolnych obiektach z polami `box` i `track_id`.
Jeśli obiekt ma już track_id (np. od części A) – zostaje zachowany.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from src.config import seconds_to_frames
from src.types import Box

log = logging.getLogger(__name__)


class Trackable(Protocol):
    box: Box
    track_id: int | None


@dataclass
class Track:
    track_id: int
    box: Box
    last_frame: int


class IoUTracker:
    """Zachłanne dopasowanie: najpierw pary o największym podobieństwie."""

    def __init__(self, params: dict[str, Any], fps: float) -> None:
        self.iou_threshold = params["iou_threshold"]
        self.center_dist_frac = params["center_dist_frac"]
        self.max_age = seconds_to_frames(params["max_age_s"], fps)
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, items: list[Trackable], frame_id: int) -> list[int]:
        """Uzupełnia track_id w `items` (w miejscu). Zwraca listę id tracków, które wygasły."""
        pending = [item for item in items if item.track_id is None]
        for item in items:
            if item.track_id is not None:
                self._touch(item.track_id, item.box, frame_id)
        self._match_pending(pending, frame_id)
        return self._remove_expired(frame_id)

    def _match_pending(self, pending: list[Trackable], frame_id: int) -> None:
        """Dopasowuje obiekty bez id do istniejących tracków albo zakłada nowe."""
        free_tracks = {tid: t for tid, t in self.tracks.items() if t.last_frame < frame_id}
        for score, item_idx, tid in self._candidate_pairs(pending, free_tracks):
            item = pending[item_idx]
            if item.track_id is None and tid in free_tracks:
                item.track_id = tid
                self._touch(tid, item.box, frame_id)
                del free_tracks[tid]
        for item in pending:
            if item.track_id is None:
                item.track_id = self._new_id()
                self._touch(item.track_id, item.box, frame_id)

    def _candidate_pairs(self, pending: list[Trackable],
                         tracks: dict[int, Track]) -> list[tuple[float, int, int]]:
        """Wszystkie dopuszczalne pary (podobieństwo, indeks obiektu, id tracka), od najlepszej."""
        pairs = []
        for i, item in enumerate(pending):
            for tid, track in tracks.items():
                score = self._similarity(item.box, track.box)
                if score > 0:
                    pairs.append((score, i, tid))
        return sorted(pairs, reverse=True)

    def _similarity(self, a: Box, b: Box) -> float:
        """IoU, a dla małych, szybko przesuwających się plam – bliskość środków."""
        iou = a.iou(b)
        if iou >= self.iou_threshold:
            return 1.0 + iou                      # pary z IoU zawsze przed parami „po odległości”
        (ax, ay), (bx, by) = a.center, b.center
        dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
        limit = self.center_dist_frac * max(a.diagonal, b.diagonal)
        return 1.0 - dist / limit if limit > 0 and dist < limit else 0.0

    def _touch(self, tid: int, box: Box, frame_id: int) -> None:
        self.tracks[tid] = Track(tid, box, frame_id)

    def _new_id(self) -> int:
        while self._next_id in self.tracks:
            self._next_id += 1
        self._next_id += 1
        return self._next_id - 1

    def _remove_expired(self, frame_id: int) -> list[int]:
        expired = [tid for tid, t in self.tracks.items() if frame_id - t.last_frame > self.max_age]
        for tid in expired:
            del self.tracks[tid]
        return expired


if __name__ == "__main__":
    from dataclasses import dataclass as _dc

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    @_dc
    class Item:
        box: Box
        track_id: int | None = None

    tracker = IoUTracker({"iou_threshold": 0.2, "center_dist_frac": 1.5, "max_age_s": 0.5}, fps=30)
    for f in range(3):
        items = [Item(Box(10 + 3 * f, 10, 30 + 3 * f, 20)), Item(Box(200, 200, 220, 210))]
        tracker.update(items, f)
        log.info("klatka %d: id = %s", f, [i.track_id for i in items])
