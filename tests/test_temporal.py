"""Testy histerezy: sekundy -> klatki przy różnych FPS."""
import pytest

from src.config import seconds_to_frames
from src.fusion.cascade import Decision
from src.fusion.feature_classifier import Zone
from src.fusion.temporal import TemporalFilter, group_into_vehicles
from src.types import BeaconCandidate, Box


def alarm(track_id=1, box=Box(10, 10, 20, 15), vehicle=Box(0, 10, 40, 50), conf=0.8):
    cand = BeaconCandidate(0, box, 0.9, track_id)
    return Decision(cand, Zone.YES, 0.9, True, "test", vehicle_box=vehicle, lightbar_box=box, confidence=conf)


def first_active_frame(filt, frames):
    for f in range(frames):
        if filt.update([alarm()], f):
            return f
    return None


@pytest.mark.parametrize("fps,expected", [(25, 2), (30, 2), (60, 5)])
def test_on_delay_in_seconds(fps, expected):
    # on_delay 0.1 s: 25 FPS -> 3 klatki (0,1,2), 30 -> 3, 60 -> 6
    filt = TemporalFilter({"on_delay_s": 0.1, "off_delay_s": 1.0, "lightbar_memory_s": 0.5}, fps)
    assert first_active_frame(filt, 20) == expected


@pytest.mark.parametrize("fps", [25, 30, 60])
def test_off_delay_survives_blink_gaps(fps):
    filt = TemporalFilter({"on_delay_s": 0.0, "off_delay_s": 0.5, "lightbar_memory_s": 0.5}, fps)
    filt.update([alarm()], 0)
    off = seconds_to_frames(0.5, fps)              # 25 FPS -> 13, 30 -> 15, 60 -> 30
    assert filt.update([], off - 1)                # nadal aktywny w przerwie migania
    assert not filt.update([], off)                # po off_delay wyłączony


def test_non_alarm_decisions_do_not_confirm():
    filt = TemporalFilter({"on_delay_s": 0.0, "off_delay_s": 1.0, "lightbar_memory_s": 0.5}, 30)
    d = alarm()
    d.alarm = False
    assert filt.update([d], 0) == []


def test_two_lights_on_one_vehicle_grouped():
    a = alarm(1, Box(10, 10, 15, 15), conf=0.9)
    b = alarm(2, Box(20, 10, 25, 15), conf=0.7)
    vehicles = group_into_vehicles([a, b])
    assert len(vehicles) == 1
    assert vehicles[0].lightbar_box == Box(10, 10, 25, 15)
    assert vehicles[0].confidence == 0.9


def test_two_separate_vehicles():
    a = alarm(1, vehicle=Box(0, 0, 40, 40))
    b = alarm(2, box=Box(210, 10, 220, 15), vehicle=Box(200, 0, 240, 40))
    assert len(group_into_vehicles([a, b])) == 2


def test_alternating_lights_give_full_lightbar():
    filt = TemporalFilter({"on_delay_s": 0.0, "off_delay_s": 1.0, "lightbar_memory_s": 0.5}, 30)
    filt.update([alarm(1, Box(10, 10, 15, 15))], 0)
    active = filt.update([alarm(1, Box(20, 10, 25, 15))], 4)     # ten sam track, drugie światło
    assert active[0].lightbar_box == Box(10, 10, 25, 15)
    active = filt.update([alarm(1, Box(20, 10, 25, 15))], 30)    # stara ramka wypadła z okna
    assert active[0].lightbar_box == Box(20, 10, 25, 15)
