"""RoiVerifier: wynik bez koguta (verify_negative_classes) sprawdzany częściej niż wynik z kogutem."""
from src.inference.roi_verifier import RoiVerifier
from src.types import Box, VehicleDetection

FPS = 30.0
CFG = {"verify_interval_s": 0.5, "verify_negative_interval_s": 0.1, "verify_negative_classes": ["lightbar"]}


def _det(name: str) -> VehicleDetection:
    return VehicleDetection(Box(0, 0, 10, 10), name, 0.9)


def test_negative_result_rechecked_sooner():
    v = RoiVerifier(detector=None, detector_cfg=CFG, fps=FPS)
    v.cache[1] = (0, [_det("car")])                 # pojazd, ale model kogutów nic nie znalazł
    v.cache[2] = (0, [_det("car"), _det("lightbar")])
    v.frame_id = 4                                  # 0.13 s później
    assert not v._is_fresh(1)                       # brak koguta → ponowne sprawdzenie
    assert v._is_fresh(2)                           # kogut jest → wynik ważny do 0.5 s
    v.frame_id = 16
    assert not v._is_fresh(2)


def test_without_negative_settings_behaves_as_before():
    v = RoiVerifier(detector=None, detector_cfg={"verify_interval_s": 0.5}, fps=FPS)
    v.cache[1] = (0, [_det("car")])
    v.frame_id = 4
    assert v._is_fresh(1)
