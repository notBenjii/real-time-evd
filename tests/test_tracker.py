"""Testy trackera IoU."""
from dataclasses import dataclass

from src.tracking.tracker import IoUTracker
from src.types import Box

PARAMS = {"iou_threshold": 0.2, "center_dist_frac": 1.5, "max_age_s": 0.1}


@dataclass
class Item:
    box: Box
    track_id: int | None = None


def test_same_object_keeps_id():
    tracker = IoUTracker(PARAMS, fps=30)
    first = [Item(Box(0, 0, 10, 10)), Item(Box(100, 100, 110, 110))]
    tracker.update(first, 0)
    second = [Item(Box(101, 101, 111, 111)), Item(Box(1, 0, 11, 10))]
    tracker.update(second, 1)
    assert second[0].track_id == first[1].track_id
    assert second[1].track_id == first[0].track_id


def test_small_fast_blob_matched_by_center_distance():
    tracker = IoUTracker(PARAMS, fps=30)
    a = Item(Box(0, 0, 4, 4))
    tracker.update([a], 0)
    b = Item(Box(5, 0, 9, 4))          # IoU = 0, ale blisko
    tracker.update([b], 1)
    assert a.track_id == b.track_id


def test_external_track_id_is_preserved_and_not_reused():
    tracker = IoUTracker(PARAMS, fps=30)
    ext = Item(Box(0, 0, 10, 10), track_id=1)
    new = Item(Box(500, 500, 510, 510))
    tracker.update([ext, new], 0)
    assert ext.track_id == 1 and new.track_id != 1


def test_track_expires_after_max_age_seconds():
    tracker = IoUTracker(PARAMS, fps=30)   # 0.1 s przy 30 FPS = 3 klatki
    a = Item(Box(0, 0, 10, 10))
    tracker.update([a], 0)
    assert tracker.update([], 3) == []
    assert tracker.update([], 4) == [a.track_id]


def test_two_items_never_share_track():
    tracker = IoUTracker(PARAMS, fps=30)
    tracker.update([Item(Box(0, 0, 10, 10))], 0)
    items = [Item(Box(0, 0, 10, 10)), Item(Box(1, 1, 11, 11))]
    tracker.update(items, 1)
    assert items[0].track_id != items[1].track_id
