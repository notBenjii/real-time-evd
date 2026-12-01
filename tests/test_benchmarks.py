"""Narzędzia benchmarków: przygotowanie wejścia do kwantyzacji i tabela wyników."""
import numpy as np

from scripts.benchmark_pipeline import to_markdown, variants
from scripts.quantize_int8 import to_model_input


def test_model_input_is_rgb_nchw_normalized():
    image = np.zeros((4, 6, 3), np.uint8)
    image[..., 0] = 255                                   # niebieski w BGR
    x = to_model_input(image)
    assert x.shape == (1, 3, 4, 6) and x.dtype == np.float32
    assert x[0, 2].max() == 1.0 and x[0, 0].max() == 0.0   # niebieski trafia do kanału B (ostatni w RGB)


def test_markdown_table_has_all_variants():
    results = {name: {"fps_median": 10.0, "stage_ms_per_frame": {"1_beacon": 1.5}}
               for name in variants("GPU", "x.xml")}
    table = to_markdown(results, {"video": "v.mp4", "frames": 10, "repeats": 1, "date": "dziś"})
    assert all(f"| {name} | 10.0 |" in table for name in results) and "| 1.5 |" in table
