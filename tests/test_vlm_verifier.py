"""Weryfikator VLM z atrapą modelu: nie blokuje alarmu, „nie” wycofuje, ponowne pytanie przywraca."""
import threading

import numpy as np
import pytest

from src.config import load_config, resolve_path
from src.fusion.vlm_verifier import VlmVerifier, crop_vehicle, parse_verdict
from src.types import Box, EmergencyVehicle

FRAME = np.zeros((360, 640, 3), np.uint8)
PARAMS = {**load_config()["vlm_verifier"], "enabled": True, "recheck_s": 1.0, "queue_size": 2}


class FakeBackend:
    """Odpowiada kolejnymi tekstami z listy; `gate` pozwala wstrzymać odpowiedź (wolny model)."""

    def __init__(self, answers, gate=None):
        self.answers, self.gate, self.images = list(answers), gate, []

    def ask(self, image_rgb):
        if self.gate:
            self.gate.wait(5)
        self.images.append(image_rgb)
        return self.answers.pop(0) if self.answers else "yes"


def vehicle(tid=1):
    return EmergencyVehicle(0.9, Box(100, 100, 200, 180), Box(140, 95, 160, 105), track_id=tid)


def verifier(backend, **overrides):
    return VlmVerifier({**PARAMS, **overrides}, backend_factory=lambda params: backend)


@pytest.mark.parametrize("text,expected", [("Yes", True), ("yes.", True), ("'No'", False), ("nie", False),
                                           ("Tak, to karetka", True), ("maybe", None), ("", None)])
def test_parse_verdict(text, expected):
    assert parse_verdict(text) is expected


def test_first_alarm_never_waits_for_model():
    gate = threading.Event()                               # model „liczy” – odpowiedź wstrzymana
    v = verifier(FakeBackend(["no"], gate))
    kept, retracted = v.update(FRAME, 0.0, [vehicle()])
    assert len(kept) == 1 and retracted == [] and kept[0].vlm_verdict is None
    gate.set()


def test_no_retracts_and_recheck_yes_restores():
    v = verifier(FakeBackend(["no", "yes"]))
    v.update(FRAME, 0.0, [vehicle()])
    v.wait_idle()
    kept, retracted = v.update(FRAME, 0.5, [vehicle()])
    assert kept == [] and len(retracted) == 1 and retracted[0].vlm_verdict is False
    v.update(FRAME, 1.2, [vehicle()])                      # po recheck_s – nowe pytanie
    v.wait_idle()
    kept, _ = v.update(FRAME, 1.3, [vehicle()])
    assert len(kept) == 1 and kept[0].vlm_verdict is True
    assert v.stats()["queries"] == 2 and v.stats()["answers"] == 2


def test_new_episode_forgets_old_verdict():
    v = verifier(FakeBackend(["no", "yes"]))
    v.update(FRAME, 0.0, [vehicle()])
    v.wait_idle()
    v.update(FRAME, 0.1, [])                               # alarm zgasł – koniec epizodu
    kept, _ = v.update(FRAME, 0.2, [vehicle()])            # ten sam numer, nowy epizod
    assert len(kept) == 1 and kept[0].vlm_verdict is None


def test_unknown_answer_and_broken_model_keep_alarm():
    v = verifier(FakeBackend(["hmm"]))
    v.update(FRAME, 0.0, [vehicle()])
    v.wait_idle()
    assert len(v.update(FRAME, 0.1, [vehicle()])[0]) == 1

    def broken(params):
        raise FileNotFoundError("brak modelu")
    v = VlmVerifier(PARAMS, backend_factory=broken)
    v.wait_idle()
    assert len(v.update(FRAME, 0.0, [vehicle()])[0]) == 1 and "brak modelu" in v.stats()["error"]


def test_disabled_passes_through_and_crop_is_rgb_square():
    v = VlmVerifier({**PARAMS, "enabled": False})
    assert v.update(FRAME, 0.0, [vehicle()]) == ([vehicle()], [])
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[..., 0] = 255                                    # niebieski w BGR
    crop = crop_vehicle(frame, Box(100, 100, 200, 180), 0.3, 64)
    assert crop.shape == (64, 64, 3) and crop[..., 2].min() == 255   # w RGB niebieski = kanał 2


@pytest.mark.skipif(not resolve_path(PARAMS["model_dir"]).exists(), reason="brak modelu VLM w models/vlm/")
def test_real_model_answers_on_dark_frame():
    pytest.importorskip("openvino_genai")
    v = VlmVerifier({**PARAMS, "device": "CPU"})
    v.update(FRAME, 0.0, [vehicle()])                      # czarna klatka – nie ma pojazdu z kogutem
    v.wait_idle(timeout_s=120)
    assert v.stats()["answers"] == 1 and v.stats()["error"] is None
    assert v.update(FRAME, 0.1, [vehicle()])[1], "VLM powinien wycofać alarm na czarnej klatce"
