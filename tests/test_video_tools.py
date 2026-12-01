"""Skrypty do nowych filmów: linki, kolejka oznaczania, klatki-negatywy."""
from pathlib import Path

from scripts.extract_frames import extract, load_split, negative_videos
from scripts.fetch_videos import parse_links, safe_name
from scripts.label_queue import unlabeled_videos
from scripts.make_synthetic_video import make_synthetic_video
from src.config import load_config


def test_parse_links_and_names(tmp_path):
    links = tmp_path / "links.txt"
    links.write_text("# komentarz\nhttps://youtu.be/abc  karetka noc 1\n\nhttps://youtu.be/def # bez nazwy\n")
    assert parse_links(links) == [("https://youtu.be/abc", "karetka_noc_1"), ("https://youtu.be/def", None)]
    assert safe_name("Wóz strażacki / noc!") == "W_z_stra_acki_noc"


def test_label_queue_lists_only_unlabeled(tmp_path):
    videos, labels = tmp_path / "videos", tmp_path / "labels"
    videos.mkdir(), labels.mkdir()
    for name in ("a.mp4", "b.mp4", "synthetic.mp4"):
        (videos / name).write_bytes(b"x")
    (labels / "a.json").write_text('{"video": "a.mp4", "category": "negative", "intervals": []}')
    assert [v.name for v in unlabeled_videos(videos, labels)] == ["b.mp4"]


def test_negative_videos_and_extract(tmp_path):
    videos, labels = tmp_path / "videos", tmp_path / "labels"
    videos.mkdir(), labels.mkdir()
    make_synthetic_video(videos / "neg.mp4", seconds=3)
    make_synthetic_video(videos / "pos.mp4", seconds=1)
    (labels / "neg.json").write_text('{"video": "neg.mp4", "category": "hard_negative_dashcam", "intervals": []}')
    (labels / "pos.json").write_text('{"video": "pos.mp4", "category": "positive", '
                                     '"intervals": [{"start_s": 0.2, "end_s": 0.8}]}')
    assert [v.name for v in negative_videos(videos, labels)] == ["neg.mp4"]      # positive pominięty
    count = extract(videos / "neg.mp4", tmp_path / "out", 1.0, load_config()["video"])
    assert count == 3
    assert sorted(p.read_text() for p in (tmp_path / "out/labels").glob("*.txt")) == ["", "", ""]


def test_split_file_defaults(tmp_path):
    assert load_split(tmp_path / "missing.yaml") == {"train": [], "test": []}
    assert "skrzyzowanie.mp4" in load_split(Path("labels/split.yaml"))["test"]
