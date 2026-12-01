"""Frontend bez przeglądarki (streamlit AppTest): start, analiza filmu, wyniki, wcześniejsze przebiegi."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import load_config, resolve_path

APP = str(resolve_path("app/streamlit_app.py"))
CFG = load_config()
pytestmark = pytest.mark.skipif(
    not resolve_path(CFG["detector"]["models"]["vehicle_model"]["model_xml"]).exists(), reason="brak modelu")


@pytest.fixture
def synthetic_video():
    from scripts.make_synthetic_video import make_synthetic_video
    path = resolve_path("videos/synthetic.mp4")
    if not path.exists():
        make_synthetic_video(path)
    return path


def test_app_starts_without_errors(synthetic_video):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label.split()[-1] for t in at.tabs] == ["Analiza", "Wyniki"]
    assert "Analizuj" in [b.label for b in at.button]


def test_no_emoji_in_interface_code():
    """Ikony wyłącznie z Material Symbols – żadnych emoji w kodzie interfejsu."""
    import re
    from pathlib import Path
    emoji = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
    for path in Path(resolve_path("app")).glob("*.py"):
        found = emoji.findall(path.read_text(encoding="utf-8"))
        assert not found, f"{path.name}: {found}"


def test_analysis_runs_and_shows_results(synthetic_video):
    at = AppTest.from_file(APP, default_timeout=180).run()
    files = next(s for s in at.selectbox if s.label == "Plik")
    files.set_value(synthetic_video).run()
    next(b for b in at.button if b.label == "Analizuj").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Gotowe" in s.value for s in at.success)
    labels = [m.label for m in at.metric]
    assert "FPS pipeline'u" in labels and "Klatki z alarmem" in labels
