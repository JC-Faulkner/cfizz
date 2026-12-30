"""Check that example and visualization readers preserve chromosome IDs."""
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cfizz.io.paths import compartment as compartment_paths
from cfizz.viz.compartment import calculate_chromosome_data, slice_compartment_region


CHROMS = ["1", "01", "NA", "NULL"]


@pytest.fixture
def load_example(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def load(number):
        (script,) = examples.rglob(f"{number}_*.py")
        spec = spec_from_file_location(f"example_{number}", script)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def eigenvectors(tmp_path):
    track = tmp_path / "eigenvectors.tsv"
    track.write_text("chrom\tstart\tend\tE1\tcompartment\tphasing_status\n" + "".join(
        f"{chrom}\t0\t10\t{value}\tA-like\tphased\n"
        for chrom, value in zip(CHROMS, ["1", "2", "3", "NA"])
    ))
    return track


@pytest.mark.parametrize("function", ["compute_tad_pileup", "compute_tad_oe_pileup"])
def test_primary_pileup_preserves_boundary_ids(tmp_path, monkeypatch, load_example, function):
    from cfizz.analyze import oe
    from cfizz.viz import pileup

    stage = load_example("5_3")
    boundaries = tmp_path / "boundaries.tsv"
    boundaries.write_text("chrom\tstart\tend\tstrength\n" + "".join(
        f"{chrom}\t0\t10\tNA\n" for chrom in CHROMS
    ))
    captured = []
    monkeypatch.setattr(stage, "tad_boundaries_path", lambda *_: boundaries)
    monkeypatch.setattr(oe, "compute_expected_cis_per_sample", lambda *args, **kwargs: [None])
    monkeypatch.setattr(pileup, "plot_multi_tad_boundary_pileup",
                        lambda **kwargs: captured.extend(kwargs["boundaries_list"]))

    getattr(stage, function)({"sample": "sample.mcool"}, tmp_path, 100, 10, 72)

    (table,) = captured
    assert table.chrom.tolist() == CHROMS
    assert table.strength.isna().all()


def test_stability_example_preserves_chromosome_ids(eigenvectors, monkeypatch, capsys, load_example):
    stage = load_example("5_4")
    monkeypatch.setattr(sys, "argv", [stage.__file__, str(eigenvectors), str(eigenvectors)])

    stage.main()

    result = pd.read_csv(StringIO(capsys.readouterr().out), sep="\t", keep_default_na=False)
    assert set(result.chrom) == set(CHROMS)
    assert result.set_index("chrom").n_paired.to_dict() == dict(zip(CHROMS, [1, 1, 1, 0]))


@pytest.mark.parametrize("number", ["6_2", "6_3"])
def test_differential_loops_preserve_anchor_ids(tmp_path, load_example, number):
    stage = load_example(number)
    comparison = "var--nor"
    comparison_dir = tmp_path / comparison
    loops = comparison_dir / "loops"
    loops.mkdir(parents=True)
    (loops / "1_1_var_unique_loops.tsv").write_text(
        "chrom1\tstart1\tchrom2\tstart2\n" + "".join(
            f"chr17\t0\t{chrom}\t10\n" for chrom in CHROMS
        ) + "chr17\t0\t\tNA\nchr18\t0\tNA\t10\n"
    )
    logger = logging.getLogger(__name__)
    if number == "6_2":
        result = stage.read_loop_diff_regions(tmp_path, comparison, ["gain"], logger)
    else:
        result = stage.read_diff_loops(comparison_dir, comparison, "gain", logger)

    assert result.chrom1.tolist() == ["chr17"] * 5
    assert result.chrom2.iloc[:4].tolist() == CHROMS
    assert pd.isna(result.chrom2.iloc[-1])
    assert pd.isna(result.start2.iloc[-1])


def test_differential_compartment_keeps_chromosome_groups(tmp_path, monkeypatch, load_example):
    stage = load_example("6_2")
    monkeypatch.setattr(stage, "ALLOWED_CHROMS", CHROMS)
    comparison = "var--nor"
    compartment = tmp_path / comparison / "compartment"
    compartment.mkdir(parents=True)
    (compartment / f"compartment_{comparison}_diff.tsv").write_text(
        "chrom\tstart\tend\tcompartment_change_var\n" + "".join(
            f"{chrom}\t0\t10\tA_to_B\n" for chrom in [*CHROMS, "other"]
        )
    )

    result = stage.read_compartment_diff_regions(
        tmp_path, comparison, ["A_to_B"], logging.getLogger(__name__)
    )

    assert result.chrom.tolist() == CHROMS
    assert result.bin_count.tolist() == [1] * len(CHROMS)


@pytest.mark.parametrize("chrom", CHROMS)
def test_compartment_visualization_reads_exact_chromosome(tmp_path, eigenvectors, chrom):
    paths = compartment_paths("sample", tmp_path, chrom, 10)
    eigenvectors.replace(paths["eig_tsv"])
    np.save(paths["oe_npy"], np.ones((1, 1)))

    cached, _ = calculate_chromosome_data("unused", chrom, 10, "unused", tmp_path, load_only=True)
    sliced = slice_compartment_region((
        paths["eig_tsv"], paths["oe_npy"], "sample", 0, chrom, 10, 0, 10, tmp_path, 1,
    ))

    assert cached.chrom.tolist() == [chrom]
    assert sliced["status"] == "success", sliced.get("error")
    pd.testing.assert_frame_equal(sliced["eig_df"], cached)
    assert pd.isna(cached.E1.iloc[0]) == (chrom == "NULL")


def test_saddle_reader_preserves_chromosome_ids(tmp_path, eigenvectors, monkeypatch):
    from cfizz.api.integrated import saddle_plot

    cooler = SimpleNamespace(filename=str(eigenvectors), root="/")
    monkeypatch.setattr(saddle_plot, "open_cooler", lambda *_: cooler)

    def saddle_matrix(*, track, **kwargs):
        assert track.chrom.tolist() == CHROMS
        assert pd.isna(track.E1.iloc[-1])
        return np.ones((1, 1)), np.ones((1, 1))

    monkeypatch.setattr(saddle_plot, "calculate_saddle_matrix", saddle_matrix)
    result = saddle_plot.process_saddle_sample((
        "sample.cool", eigenvectors, "sample", 0, tmp_path, 2, "cis", 1,
    ))

    assert result["status"] == "success", result.get("error")
