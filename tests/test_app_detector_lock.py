"""Jedna analiza naraz na wspólnym detektorze frontendu (dwie karty przeglądarki dawały KeyError: 0)."""
import threading
import time

from app.analysis import detector_lock, exclusive


def test_same_settings_share_one_lock_and_different_settings_do_not():
    assert detector_lock('{"a": 1}') is detector_lock('{"a": 1}')
    assert detector_lock('{"a": 1}') is not detector_lock('{"a": 2}')


def test_second_analysis_waits_for_the_first_and_is_told_so():
    lock = threading.Lock()
    inside, overlaps, waits = [0], [], []
    started = threading.Event()

    def analysis(name: str) -> None:
        with exclusive(lock, lambda: waits.append(name)):
            inside[0] += 1
            overlaps.append(inside[0])
            started.set()
            time.sleep(0.2)
            inside[0] -= 1

    first = threading.Thread(target=analysis, args=("pierwsza",))
    first.start()
    started.wait(1)
    second = threading.Thread(target=analysis, args=("druga",))
    second.start()
    first.join(2)
    second.join(2)

    assert overlaps == [1, 1]          # nigdy dwie naraz
    assert waits == ["druga"]          # komunikat tylko dla czekającej
    assert not lock.locked()


def test_lock_is_released_when_analysis_fails():
    lock = threading.Lock()
    try:
        with exclusive(lock, lambda: None):
            raise RuntimeError("przerwana analiza")
    except RuntimeError:
        pass
    assert not lock.locked()
