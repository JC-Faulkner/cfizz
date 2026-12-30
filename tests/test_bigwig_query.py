import numpy as np
import pytest
from matplotlib.figure import Figure

from cfizz.api.integrated.tracks.simple import GenomeRange, create_track


@pytest.fixture
def bigwig_track(tmp_path):
    pybigwig = pytest.importorskip('pyBigWig')
    path = tmp_path / 'signal.bw'
    with pybigwig.open(str(path), 'w') as writer:
        writer.addHeader([('chr1', 100)])
        writer.addEntries(['chr1'], [0], ends=[20], values=[2.0])

    track = create_track(path, number_of_bins=4, plot_type='line')
    try:
        yield track
    finally:
        track.bw.close()


@pytest.mark.parametrize('region', [GenomeRange('chr2', 0, 20), GenomeRange('chr1', 80, 120)])
def test_bigwig_query_failure_reports_file_and_region(bigwig_track, region):
    ax = Figure().subplots()
    with pytest.raises(RuntimeError, match='Could not query BigWig') as error:
        bigwig_track.plot(ax, region)
    assert bigwig_track.file_path in str(error.value)
    assert str(region) in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.parametrize('start,expected_score', [(0, 2.0), (40, 0.0)])
def test_bigwig_valid_regions_plot_signal_or_zero(bigwig_track, start, expected_score):
    ax = Figure().subplots()
    bigwig_track.plot(ax, GenomeRange('chr1', start, start + 20))
    assert len(ax.lines) == 1
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), np.full(4, expected_score))
