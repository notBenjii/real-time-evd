"""INTEGRATION_GUIDE – jak korzystać z Pre-AI (część A) w repo zespołu.

1) GŁÓWNA ŚCIEŻKA – pipeline zespołu (już podpięte w config.yaml):

    beacon:
      source: "src.interface.pre_ai_source:PreAIBeaconSource"

   `python -m src.pipeline.run_video videos/film.mp4` – kandydaci z Pre-AI trafiają do klasyfikatora
   cech i kaskady (NO / UNSURE / YES → YOLO na wycinku). Parametry: `beacon_a` w config.yaml.

2) SAMODZIELNIE – pakiety z RAM (np. własny detektor na wycinku):

    from src.beacon_a.pre_ai_pipeline import PreAISession
    with PreAISession("videos/film.mp4") as session:          # config z config.yaml
        for packet in session:
            boxes = my_detector(packet.get_roi_crop())        # widok bez kopii

   Pola pakietu: get_roi_crop(), crop_xyxy_to_frame(x1, y1, x2, y2), frame_bgr, roi_px,
   recommended_roi_norm, frame_probability, emergency_score, amber_score, active_event_id,
   spatial_prob_grid (9x16), tracks (LightTrack: color, hz, spectral_purity, spectral_snr,
   is_paired_lightbar, is_reflection, track_prob, bbox_norm…), light_mode, mean_luma, ego_dx/dy.

   Bufor ma `beacon_a.pre_ai.session.buffer_size` miejsc i NIGDY nie blokuje Pre-AI: wolny konsument
   dostaje najlepszy świeży pakiet (szczyt błysku), a stare są nadpisywane.

Przykład (detektor to atrapa):  python -m src.beacon_a.INTEGRATION_GUIDE videos/film.mp4
"""
from __future__ import annotations

import logging
import sys

import numpy as np

from .pre_ai_pipeline import PreAISession

log = logging.getLogger(__name__)
DEMO_BOX_FRAC = (0.3, 0.2, 0.7, 0.8)      # atrapa: stała ramka w ułamkach wycinka
DEMO_CONFIDENCE = 0.5


def my_detector(crop: np.ndarray) -> list[tuple[float, float, float, float, float]]:
    """ATRAPA – tu wywołanie modelu zespołu. Zwraca (x1, y1, x2, y2, conf) we współrzędnych WYCINKA."""
    h, w = crop.shape[:2]
    fx1, fy1, fx2, fy2 = DEMO_BOX_FRAC
    return [(fx1 * w, fy1 * h, fx2 * w, fy2 * h, DEMO_CONFIDENCE)]


def main(video_path: str) -> None:
    with PreAISession(video_path) as session:
        for packet in session:
            for x1, y1, x2, y2, conf in my_detector(packet.get_roi_crop()):
                box_full = packet.crop_xyxy_to_frame(x1, y1, x2, y2)
                log.info("event=%d frame=%d pre_ai=%.2f det=%.2f bbox=%s", packet.active_event_id,
                         packet.frame_idx, packet.frame_probability, conf, box_full)
        log.info("bufor: %s", session.buffer_stats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("Użycie: python -m src.beacon_a.INTEGRATION_GUIDE <film.mp4>")
    main(sys.argv[1])
