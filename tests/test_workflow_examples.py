"""Check CLI status and how the example stages exchange their outputs."""
from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import pytest


def copy_example(tmp_path, number):
    examples = Path(__file__).resolve().parents[1] / "examples"
    (source,) = examples.rglob(f"{number}_*.py")
    target = tmp_path / source.relative_to(examples.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def load_example(tmp_path, number, monkeypatch):
    script = copy_example(tmp_path, number)
    spec = spec_from_file_location("example_" + number, script)
    module = module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with warnings.catch_warnings():
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("number", ["5_1", "5_2", "5_3", "6_1", "6_2", "6_3"])
def test_missing_inputs_fail_cli(tmp_path, number):
    script = copy_example(tmp_path, number)
    args = ["--run_mode", "plot"] if number == "6_1" else []
    result = subprocess.run(
        [sys.executable, str(script), *args], cwd=tmp_path, capture_output=True,
        text=True, timeout=90,
    )
    assert "ModuleNotFoundError" not in result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode != 0, result.stdout


def test_plot_uses_only_cached_data(tmp_path):
    script = copy_example(tmp_path, "6_1")
    output = tmp_path / "differential"
    comparison = output / "hiPSC_var--hiPSC_nor"
    tables = {
        "compartment/compartment_plot_data.tsv": (
            "chrom start end E1_control E1_hiPSC_var compartment_change_hiPSC_var\n"
            "chr17 0 100000 0.4 0.5 Stable_A\nchr17 100000 200000 -0.2 -0.3 Stable_B\n"
        ),
        "loops/loops_plot_data.tsv": (
            "sample total Stable Unique Stable_pct Unique_pct\n"
            "hiPSC_nor 2 1 1 50 50\nhiPSC_var 2 1 1 50 50\n"
        ),
    }
    for window in (5, 10, 50):
        tables[f"tad_boundary/{window}b/tad_plot_data.tsv"] = (
            "view total Stable_boundary Stable_boundary_pct Boundary_shift "
            "Boundary_shift_pct Unique_boundary Unique_boundary_pct\n"
            "hiPSC_var 4 2 50 1 25 1 25\nhiPSC_nor 4 2 50 1 25 1 25\n"
        )
    for name, data in tables.items():
        path = comparison / name
        path.parent.mkdir(parents=True)
        path.write_text(data.replace(" ", "\t"))
    times = {p: p.stat().st_mtime_ns for p in comparison.rglob("*.tsv")}
    subprocess.run(
        [sys.executable, str(script), "--run_mode", "plot", "--output_dir", str(output)],
        check=True, cwd=tmp_path, timeout=90,
    )
    assert times == {p: p.stat().st_mtime_ns for p in comparison.rglob("*.tsv")}
    plots = list(comparison.rglob("*.png"))
    assert len(plots) == len(tables)
    assert all(p.stat().st_size and p.with_suffix(".svg").stat().st_size for p in plots)


def test_saddle_failure_is_reported(tmp_path, monkeypatch):
    from cfizz.api.integrated import saddle_plot

    stage = load_example(tmp_path, "5_3", monkeypatch)
    for sample in stage.SAMPLES:
        folder = Path(stage.OUTPUT_DIR) / "1_computation" / "compartment" / sample
        folder.mkdir(parents=True)
        (folder / f"eigenvector.{sample}.100k.tsv").touch()

    def failed(**kwargs):
        return {"status": "error", "error": "missing E1"}

    monkeypatch.setattr(saddle_plot, "generate_single_saddle", failed)
    monkeypatch.setattr(saddle_plot, "generate_multi_saddle", failed)
    results = stage.compute_saddle(stage.SAMPLES, str(tmp_path / "out"), 10, -1, 1, 1)
    assert {r[0] for r in results} == {*stage.SAMPLES, "multi"}
    assert all(r[1] == "error" for r in results)


def test_loop_differences_read_both_samples(tmp_path, monkeypatch):
    stage = load_example(tmp_path, "6_2", monkeypatch)
    loops = tmp_path / "var--nor" / "loops"
    loops.mkdir(parents=True)
    for sample, start in (("var", 10000), ("nor", 20000)):
        (loops / f"1_1_{sample}_unique_loops.tsv").write_text(
            f"chrom1\tstart1\nchr17\t{start}\nchr1\t30000\n"
        )
    data = stage.read_loop_diff_regions(
        tmp_path, "var--nor", ["gain", "lost"], logging.getLogger(__name__)
    )
    assert data.set_index("diff_type").start1.to_dict() == {"gain": 10000, "lost": 20000}
