import numpy as np
import pandas as pd
import pytest

from cfizz.analyze import assess_compartment_stability


@pytest.fixture
def calls():
    return pd.DataFrame(dict(
        chrom=["chr1"] * 5 + ["chr2"] * 2,
        start=[0, 10, 20, 30, 40, 0, 10],
        end=[10, 20, 30, 40, 50, 10, 20],
        E1=[-2, -1, 1, 2, np.nan, -1, 1],
        compartment=["B-like", "B-like", "A-like", "A-like", "unassigned", "B-like", "A-like"],
        phasing_status=["phased"] * 5 + ["weak_phasing"] * 2,
    ))


def test_signed_concordance_and_missing_support(calls):
    flipped = calls.assign(E1=-calls.E1, compartment=calls.compartment.replace(
        {"A-like": "B-like", "B-like": "A-like"}))
    result = assess_compartment_stability(calls, flipped.iloc[::-1]).set_index("chrom")
    assert result.loc["chr1", "spearman"] == pytest.approx(-1)
    assert result.loc["chr1", "label_agreement"] == 0
    assert result.loc["chr1", "n_paired"] == 4
    assert result.loc["chr1", "paired_fraction"] == .8
    assert result.loc["chr2", "n_paired"] == 0
    assert np.isnan(result.loc["chr2", "label_agreement"])
    assert np.isnan(result.loc["chr2", "spearman"])


def test_held_out_track_and_alignment_errors(calls):
    track = calls[["chrom", "start", "end"]].assign(signal=[1, 2, np.nan, 3, 9, 3, 1])
    result = assess_compartment_stability(calls, track.iloc[::-1], signal_column="signal")
    assert result.iloc[0].n_paired == 3
    assert result.iloc[0].spearman == pytest.approx(1)
    assert "label_agreement" not in result
    constant = assess_compartment_stability(calls, track.assign(signal=1), signal_column="signal")
    assert constant.spearman.isna().all()
    for bad in [track.iloc[:-1], pd.concat([track, track.iloc[:1]]), track.assign(end=track.end + 1)]:
        with pytest.raises(ValueError, match="coordinates"):
            assess_compartment_stability(calls, bad, signal_column="signal")
