"""Importing cfizz should leave notebook and application plot settings intact."""
import subprocess
import sys

import matplotlib as mpl
from matplotlib.font_manager import findfont
import pandas as pd

from cfizz.config import DEFAULT_FONT_FAMILY
from cfizz.viz.distance_decay_plot import get_sample_color, plot_distance_decay_curves


def test_import_preserves_plot_config():
    code = """
import matplotlib as mpl
mpl.use("svg")
mpl.rcParams.update({"font.family": "serif", "font.size": 13})
import cfizz
from cfizz.viz.distance_decay_plot import get_sample_color
assert mpl.get_backend().lower() == "svg"
assert mpl.rcParams["font.family"] == ["serif"]
assert mpl.rcParams["font.size"] == 13
print(get_sample_color("hiPSC_var"), get_sample_color("hiPSC_nor"))
"""
    output = subprocess.check_output(
        [sys.executable, "-W", "error", "-c", code], text=True, timeout=60,
    )
    colors = [get_sample_color(s) for s in ("hiPSC_var", "hiPSC_nor")]
    assert colors[0] != colors[1]
    assert output.split() == colors
    assert get_sample_color("hiPSC_var", {"hiPSC_var": "red"}) == "red"


def test_distance_decay_uses_available_font_and_restores_style(tmp_path):
    assert findfont(DEFAULT_FONT_FAMILY, fallback_to_default=False)
    data = pd.DataFrame({"dist_bp": [100, 200, 300], "normalized_count": [2.0, 1.5, 1.0]})
    with mpl.rc_context({"font.family": "serif", "font.size": 13}):
        plot_distance_decay_curves({"sample": data}, str(tmp_path / "decay"), dpi=72)
        assert mpl.rcParams["font.family"] == ["serif"]
        assert mpl.rcParams["font.size"] == 13
    assert (tmp_path / "decay.png").stat().st_size > 0
    assert (tmp_path / "decay.svg").stat().st_size > 0
