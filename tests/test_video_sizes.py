"""Duże i małe filmy: rozdzielczość robocza, przeliczanie ramek na piksele oryginału, obrót, 10-bit.

Film 4K tworzymy z syntetycznego (powiększenie x6 tylko na potrzeby testu) – w JSONL ramki
muszą być ~6x większe niż dla 640x360, choć pipeline pracuje na 1920x1080.
"""
import json
import shutil
import subprocess

import cv2
import pytest

from scripts.make_synthetic_video import draw_frame, make_synthetic_video
from src.config import load_config, merge_overrides, resolve_path
from src.pipeline.run_video import process_video
from src.pipeline.video_io import VideoReader, VideoWriter, work_size

# Syntetyczny „pojazd” jest niewidoczny dla YOLO -> fallback dopuszczony w każdym trybie oświetlenia.
# Model kogutów wyłączony: sprawdzamy przeliczanie ramek (z fallbacku), nie jakość detekcji.
CFG = merge_overrides(load_config(), {"cascade.fallback_box.only_in_light_modes": ["night", "dusk", "day"],
                                      "detector.models.lightbar_model.enabled": False})
needs_model = pytest.mark.skipif(not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(), reason="brak modelu")


@pytest.mark.parametrize("src,expected", [((3840, 2160), (1920, 1080)), ((640, 360), (640, 360)),
                                          ((1080, 1920), (606, 1080)), ((1919, 1081), (1916, 1080))])
def test_work_size_never_upscales(src, expected):
    assert work_size(*src, 1920, 1080) == expected


def make_4k(path, seconds=6.0, fps=30.0):
    """Syntetyczny film powiększony do 3840x2160 (nearest, żeby kolory świateł zostały ostre)."""
    writer = VideoWriter(path, fps, 3840, 2160, {**CFG["output"], "video_codecs": ["libx264"]})
    for i in range(int(seconds * fps)):
        writer.write(cv2.resize(draw_frame(i / fps, 2.0, 5.0), (3840, 2160), interpolation=cv2.INTER_NEAREST))
    writer.close()
    return path


def first_alarm(summary):
    rows = [json.loads(line) for line in summary.jsonl_path.read_text().splitlines()]
    return next(r for r in rows if r["emergency_active"])


@needs_model
def test_4k_boxes_in_original_pixels(tmp_path):
    small = process_video(make_synthetic_video(tmp_path / "s.mp4"), CFG, output_dir=tmp_path / "o1",
                          overrides={"output.write_video": False})
    big = process_video(make_4k(tmp_path / "4k.mp4"), CFG, output_dir=tmp_path / "o2",
                        overrides={"output.write_video": False})
    assert big.stats["work_resolution"] == [1920, 1080] and big.stats["source_resolution"] == [3840, 2160]
    a, b = first_alarm(small), first_alarm(big)
    assert abs(a["timestamp_s"] - b["timestamp_s"]) < 0.1
    lb_small, lb_big = a["vehicles"][0]["lightbar_box_2d"], b["vehicles"][0]["lightbar_box_2d"]
    assert lb_big == pytest.approx([6 * v for v in lb_small], abs=15)        # piksele ORYGINAŁU 4K


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="brak ffmpeg")
@pytest.mark.parametrize("extra", [["-c:v", "libx264"],                                    # 4K 8-bit
                                   ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]])
def test_4k_testsrc_decodes_to_work_resolution(tmp_path, extra):
    path = tmp_path / "testsrc.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=3840x2160:rate=10:duration=1",
                    *extra, "-preset", "ultrafast", str(path)], check=True)
    for mode in ("sw", "auto"):
        reader = VideoReader(path, {**CFG["video"], "decode": mode})
        frames = list(reader)
        reader.close()
        assert len(frames) == 10 and frames[0][2].shape == (1080, 1920, 3) and frames[0][2].dtype == "uint8"
        assert frames[5][1] == pytest.approx(0.5)                                   # czas z PTS


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="brak ffmpeg")
def test_rotation_from_metadata(tmp_path):
    src = make_synthetic_video(tmp_path / "s.mp4", seconds=1)
    rotated = tmp_path / "r.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(rotated)],
                   check=True)
    reader = VideoReader(rotated, CFG["video"])
    _, _, frame = next(iter(reader))
    reader.close()
    assert frame.shape == (640, 360, 3) and (reader.info.source_width, reader.info.source_height) == (360, 640)


def test_writer_falls_back_to_libx264_when_hw_encoder_refuses(tmp_path, monkeypatch):
    """Koder przeszedł próbę, ale odmawia przy pierwszej prawdziwej klatce -> libx264, plik poprawny."""
    import src.pipeline.video_io as vio
    monkeypatch.setattr(vio, "_codec_works", lambda *a: True)
    path = tmp_path / "out.mp4"
    writer = VideoWriter(path, 30.0, 64, 48, {**CFG["output"], "video_codecs": ["mpeg4"]})  # nv12 -> odmowa
    for i in range(10):
        writer.write(draw_frame(i / 30.0, 2.0, 5.0)[:48, :64].copy())
    writer.close()
    assert writer.codec == "libx264"
    assert sum(1 for _ in VideoReader(path, CFG["video"])) == 10
