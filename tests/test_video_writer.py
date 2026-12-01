"""Zapis wideo w osobnym wątku: wszystkie klatki trafiają do pliku, błąd kodera wraca do pętli."""
import av
import numpy as np
import pytest

from src.config import load_config
from src.pipeline.video_io import VideoWriter

CFG = {**load_config()["output"], "video_codecs": ["libx264"], "video_queue_size": 2}


def test_all_frames_written_in_order(tmp_path):
    path = tmp_path / "out.mp4"
    writer = VideoWriter(path, 30, 64, 48, CFG)
    for i in range(40):                                    # więcej niż kolejka – producent czeka
        writer.write(np.full((48, 64, 3), i * 6, np.uint8))
    writer.close()
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="gray") for f in container.decode(video=0)]
    assert len(frames) == 40 and writer.encode_s > 0
    means = [f.mean() for f in frames]
    assert means == sorted(means)                          # kolejność zachowana (jasność rośnie)


def test_encoder_error_is_raised_in_main_thread(tmp_path):
    writer = VideoWriter(tmp_path / "out.mp4", 30, 64, 48, CFG)
    writer.write(np.zeros((10, 10), np.uint8))             # zły kształt -> błąd w wątku kodera
    with pytest.raises(RuntimeError, match="Błąd kodowania wideo"):
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.close()
