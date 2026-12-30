"""Check that the integrated demos require complete inputs and plots."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import sys

import pytest


def load_demo(tmp_path, number, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples/integrated"
    (source,) = examples.glob(f"{number}_*.py")
    script = tmp_path / "examples/integrated" / source.name
    script.parent.mkdir(parents=True)
    shutil.copyfile(source, script)

    data = tmp_path / "demo/data"
    data.mkdir(parents=True)
    filenames = [
        "concordant_enhancer.chr17_75.4-76.34M.bed", "TMEM94.gtf", "FOXJ1.gtf",
        "ATAC-Seq_hiPSC_var_div_hiPSC_nor_log2.75.4-76.34M.bw",
        "RNA_hiPSC_var_div_hiPSC_nor_log2.75.4-76.34M.bw",
    ]
    for sample in ("hiPSC_nor", "hiPSC_var"):
        filenames.extend([
            f"{sample}_chr17.mcool", f"{sample}_chr17_mean.bw",
            f"{sample}_ATAC-Seq_chr17_mean.bw", f"{sample}_CUTTag-H3K27ac_chr17_mean.bw",
            f"{sample}_CUTTag-CTCF_chr17_mean.bw",
        ])
    for filename in filenames:
        (data / filename).write_text("test input\n", encoding="utf-8")

    spec = spec_from_file_location(f"demo_{number}", script)
    demo = module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(demo)
    return demo


@pytest.mark.parametrize(("number", "missing"), [
    ("7_1", "hiPSC_nor_chr17.mcool"),
    ("7_1", "hiPSC_nor_ATAC-Seq_chr17_mean.bw"),
    ("7_2", "RNA_hiPSC_var_div_hiPSC_nor_log2.75.4-76.34M.bw"),
    ("7_3", "TMEM94.gtf"),
])
def test_missing_configured_input_fails_without_rendering(tmp_path, monkeypatch, capsys, number, missing):
    demo = load_demo(tmp_path, number, monkeypatch)
    (demo.DEMO_DATA / missing).unlink()

    def unexpected_render(**kwargs):
        pytest.fail("rendering began before all configured inputs were available")

    monkeypatch.setattr(demo, "quick_plot_integrated", unexpected_render)
    assert demo.main() == 1
    captured = capsys.readouterr()
    assert missing in captured.err
    assert "完成!" not in captured.out
    assert not list(demo.OUTPUT_DIR.rglob("*"))


@pytest.mark.parametrize("raises", [False, True])
def test_partial_plot_and_merged_gtf_are_cleaned_up(tmp_path, monkeypatch, raises):
    demo = load_demo(tmp_path, "7_3", monkeypatch)
    merged_files = []

    def partial_render(**kwargs):
        gtf = Path(kwargs["tracks"][0]["file"])
        assert gtf.read_text(encoding="utf-8") == "test input\ntest input\n"
        merged_files.append(gtf)
        Path(kwargs["output"] + ".png").write_bytes(b"partial plot")
        if raises:
            raise RuntimeError("SVG writer failed")

    monkeypatch.setattr(demo, "quick_plot_integrated", partial_render)
    with pytest.raises(RuntimeError):
        demo.run_multi_gene_visualization(
            ["TMEM94", "FOXJ1"], "hiPSC_var--hiPSC_nor", "chr17:75400000-76340000"
        )
    (merged,) = merged_files
    assert not merged.exists()
    assert not list(demo.OUTPUT_DIR.iterdir())
