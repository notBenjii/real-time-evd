"""Wybór dekodera: na Windows z ffmpeg w PATH nie wolno wybrać `ffmpeg -hwaccel vaapi` (0 klatek)."""
import av.codec.hwaccel
import pytest

from scripts.make_synthetic_video import make_synthetic_video
from src.config import load_config
from src.pipeline import video_io
from src.pipeline.video_io import PyAvDecoder, VideoReader, open_decoder


@pytest.fixture
def windows_with_ffmpeg(monkeypatch):
    monkeypatch.setattr(video_io.sys, "platform", "win32")
    monkeypatch.setattr(video_io.shutil, "which", lambda name: "C:/tools/ffmpeg.exe")
    monkeypatch.setattr(av.codec.hwaccel, "hwdevices_available", lambda: [])


def test_windows_with_ffmpeg_falls_back_to_software(windows_with_ffmpeg, tmp_path):
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=1, fps=30)
    decoder = open_decoder(str(video), load_config()["video"])
    assert isinstance(decoder, PyAvDecoder)


def test_windows_with_ffmpeg_reads_all_frames(windows_with_ffmpeg, tmp_path):
    video = make_synthetic_video(tmp_path / "s.mp4", seconds=1, fps=30)
    reader = VideoReader(video, load_config()["video"])
    frames = sum(1 for _ in reader)
    reader.close()
    assert frames == 30 and reader.info.backend.startswith("pyav")


@pytest.mark.parametrize("platform,device,expected", [
    ("linux", "vaapi", True), ("darwin", "videotoolbox", True),
    ("win32", "vaapi", False), ("win32", "d3d11va", False),
])
def test_pipe_supports(monkeypatch, platform, device, expected):
    monkeypatch.setattr(video_io.sys, "platform", platform)
    assert video_io.pipe_supports(device) is expected
