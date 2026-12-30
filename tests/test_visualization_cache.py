"""Exercise cache decisions through the visualization example's main entry point."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "examples/5_2_primary_analysis_visualization.py"
    spec = spec_from_file_location("visualization_example", script)
    stage = module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(stage)

    viz_dir = tmp_path / "visualization"
    monkeypatch.setattr(stage, "VIZ_DIR", str(viz_dir))
    for label in ("COMP", "TAD", "LOOP"):
        monkeypatch.setattr(stage, f"{label}_COMPUTATION_DIR", str(tmp_path / label.lower()))

    samples = {name: str(tmp_path / f"{name}.mcool") for name in ("var", "nor")}
    monkeypatch.setattr(stage, "SAMPLES", samples)
    for name, mcool in samples.items():
        Path(mcool).write_bytes(b"test cooler input")
        inputs = {
            stage.eigenvector_path(name, stage.COMP_COMPUTATION_DIR): "E1\n0.5\n",
            stage.insulation_table(name, mcool, stage.TAD_COMPUTATION_DIR): "chrom\nchr17\n",
            stage.loop_table(name, mcool, stage.LOOP_COMPUTATION_DIR): "",
        }
        for filename, contents in inputs.items():
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    calls = []
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"/>'

    def renderer(block):
        def render(samples, viz_dir, *args):
            calls.append(block)
            names = [*samples, "multi"]
            if block in ("heatmap", "loop"):
                names.append("quick_plot_integrated")
            for name in names:
                folder = Path(viz_dir) / block / name
                folder.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (2, 2)).save(folder / "figure.png")
                (folder / "figure.svg").write_text(svg, encoding="utf-8")
                if block == "compartment" and name in samples:
                    paths = stage.compartment_paths(
                        name, folder, stage.COMPARTMENT_CHROM, stage.COMPARTMENT_RESOLUTION
                    )
                    np.save(paths["oe_npy"], np.ones((2, 2), dtype=np.float32))
                    Path(paths["oe_meta_json"]).write_text("{}", encoding="utf-8")
            return [(name, "success", 0) for name in names]

        return render

    for block in ("heatmap", "compartment", "tad", "loop"):
        monkeypatch.setattr(stage, f"visualize_{block}", renderer(block))
    return stage, viz_dir, calls


def test_caches_skip_all_blocks_and_track_legitimately_empty_loop_files(workflow, capsys):
    stage, viz_dir, calls = workflow
    assert stage.main() == 0
    assert calls == ["heatmap", "compartment", "tad", "loop"]
    calls.clear()
    capsys.readouterr()

    assert stage.main() == 0
    assert not calls
    assert capsys.readouterr().out.count("跳过整块") == 4

    loops = Path(stage.loop_table("var", stage.SAMPLES["var"], stage.LOOP_COMPUTATION_DIR))
    loops.write_text("chr17\t0\t10000\tchr17\t50000\t60000\n", encoding="utf-8")
    assert stage.main() == 0
    assert calls == ["loop"]

    calls.clear()
    loops.unlink()
    assert stage.main() == 1
    assert not calls
    assert (viz_dir / "loop/var/figure.png").is_file()
    assert not (viz_dir / "loop/.visualization-cache.json").exists()


@pytest.mark.parametrize("artifact, block", [
    ("tad/var/figure.png", "tad"),
    ("loop/multi/figure.svg", "loop"),
    ("compartment/var/var_chr17_100k.oe.npy", "compartment"),
])
def test_corrupt_output_invalidates_only_its_block(workflow, artifact, block):
    stage, viz_dir, calls = workflow
    assert stage.main() == 0
    calls.clear()
    output = viz_dir / artifact
    output.write_bytes(b"corrupt but nonempty")

    assert stage.main() == 0
    assert calls == [block]
    assert output.read_bytes() != b"corrupt but nonempty"


def test_stale_output_cannot_complete_a_rerender(workflow, monkeypatch):
    stage, viz_dir, calls = workflow
    assert stage.main() == 0
    calls.clear()
    tad_input = Path(stage.insulation_table("var", stage.SAMPLES["var"], stage.TAD_COMPUTATION_DIR))
    tad_input.write_text("chrom\nchr17\nchr18\n", encoding="utf-8")

    def partial_render(samples, viz_dir, *args):
        Image.new("RGB", (2, 2)).save(Path(viz_dir) / "tad/var/figure.png")
        return [(name, "success", 0) for name in (*samples, "multi")]

    monkeypatch.setattr(stage, "visualize_tad", partial_render)
    assert stage.main() == 1
    assert not calls
    assert not (viz_dir / "tad/.visualization-cache.json").exists()
    assert (viz_dir / "tad/var/figure.svg").is_file()


def test_invalid_new_image_cannot_create_cache(workflow, monkeypatch):
    stage, viz_dir, _ = workflow
    render_heatmap = stage.visualize_heatmap

    def corrupt_render(samples, viz_dir, *args):
        results = render_heatmap(samples, viz_dir, *args)
        (Path(viz_dir) / "heatmap/multi/figure.svg").write_text("invalid", encoding="utf-8")
        return results

    monkeypatch.setattr(stage, "visualize_heatmap", corrupt_render)
    assert stage.main() == 1
    assert not (viz_dir / "heatmap/.visualization-cache.json").exists()
