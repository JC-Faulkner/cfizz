import cooler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from cfizz.api import quick_plot_integrated
from cfizz.api.integrated import GenomeRange
from cfizz.io.insulation import read_insulation_scores
from cfizz.viz import plot_heatmap_with_tad_boundaries


def test_read_insulation_rejects_other_windows_and_positional_scores(tmp_path):
    path = tmp_path / "insulation.tsv"
    path.write_text(
        "chrom\tstart\tend\tlog2_insulation_score_500000\tis_boundary_500000\n"
        "chr1\t0\t10000\t-1.735\tTrue\n"
    )
    for missing_window in (50000, 100000):
        with pytest.raises(ValueError, match=rf"no score column for window {missing_window} bp"):
            read_insulation_scores(path, windows=missing_window)


def test_read_insulation_selects_exact_aliases_and_boolean_flags(tmp_path):
    path = tmp_path / "insulation.tsv"
    path.write_text(
        "chrom\tstart\tend\tlog2_insulation_score_500000\tinsulation_score_50000"
        "\tboundary_strength_50000\tboundary_50000\n"
        "chr1\t0\t10000\t-1.735\t-2\t0.19\t1\n"
        "chr1\t10000\t20000\t-1.5\t-3\t0.10\tFalse\n"
    )
    result = read_insulation_scores(path, windows=50000, require_boundaries=True)
    assert result['insulation_score'].tolist() == [-2, -3]
    assert result['is_boundary'].dtype == bool
    assert result['is_boundary'].tolist() == [True, False]


def test_read_insulation_score_only_requires_flags_only_for_overlay(tmp_path):
    path = tmp_path / "insulation.tsv"
    path.write_text(
        "chrom\tstart\tend\tlog2_insulation_score_50000\tboundary_strength_50000"
        "\tis_boundary_500000\n"
        "chr1\t0\t10000\t-2\t0.19\tTrue\n"
    )
    scores = read_insulation_scores(path, windows=50000)
    assert scores['insulation_score'].tolist() == [-2]
    assert scores['is_boundary'].tolist() == [False]
    with pytest.raises(ValueError, match="no boundary flags for window 50000 bp"):
        read_insulation_scores(path, windows=50000, require_boundaries=True)


@pytest.fixture(scope='module')
def contact_file(tmp_path_factory):
    path = tmp_path_factory.mktemp('overlay') / 'contact.cool'
    starts = np.arange(4) * 10000
    bins = pd.DataFrame({'chrom': 'chr1', 'start': starts, 'end': starts + 10000})
    row, col = np.triu_indices(len(bins))
    pixels = pd.DataFrame({'bin1_id': row, 'bin2_id': col, 'count': row + col + 1})
    cooler.create_cooler(str(path), bins, pixels)
    return str(path)


def _plot(contact_file, output, tracks=None, **overlays):
    quick_plot_integrated(
        hic={'file': contact_file, 'resolution': 10000, 'balance': False, **overlays},
        tracks=tracks,
        region=GenomeRange('chr1', 0, 40000),
        output=str(output),
        dpi=60,
        svg_dpi=60,
    )


@pytest.mark.parametrize(
    'overlay,contents,error',
    [
        ('insulation_path', 'corrupt\n', 'missing columns'),
        ('insulation_path', '', 'No columns to parse'),
        ('insulation_path', 'chrom\tstart\tend\tlog2_insulation_score_50000\n'
                            'chr1\t0\t10000\t-2\n', 'no boundary flags'),
        ('insulation_path', 'chrom\tstart\tend\tlog2_insulation_score_50000'
                            '\tis_boundary_50000\nchr1\t0\t10000\t-2\tinvalid\n',
                            'invalid flags'),
        ('loops_path', None, 'No such file'),
        ('loops_path', 'not a BEDPE file\n', 'Could not add loops'),
        ('loops_path', 'chr1\t0\t10000\tchr1\t20000\t30000\n'
                       'chr2\t0\t10000\tchr2\t20000\n', 'Invalid BEDPE anchor'),
    ],
)
def test_invalid_overlay_stops_plotting(tmp_path, contact_file, overlay, contents, error):
    path = tmp_path / 'overlay.tsv'
    if contents is not None:
        path.write_text(contents)
    output = tmp_path / 'heatmap'
    figures = plt.get_fignums()
    with pytest.raises(ValueError, match=error) as exc:
        _plot(contact_file, output, window_size=50000, **{overlay: str(path)})
    assert str(path) in str(exc.value)
    assert not output.with_suffix('.png').exists()
    assert not output.with_suffix('.svg').exists()
    assert plt.get_fignums() == figures


@pytest.mark.parametrize('contents', ['', 'chr2\t0\t10000\tchr2\t20000\t30000\n'])
def test_plot_accepts_valid_inputs_with_no_overlays_in_region(tmp_path, contact_file, contents):
    insulation = tmp_path / 'insulation.tsv'
    insulation.write_text(
        'chrom\tstart\tend\tlog2_insulation_score_50000\tis_boundary_50000\n'
        'chr1\t0\t10000\t\tFalse\n'
        'chr1\t10000\t20000\t-2\tFalse\n'
    )
    loops = tmp_path / 'calls.bedpe'
    loops.write_text(contents)
    output = tmp_path / 'heatmap'
    _plot(contact_file, output, insulation_path=str(insulation), window_size=50000,
          loops_path=str(loops))
    assert output.with_suffix('.png').read_bytes().startswith(b'\x89PNG')
    assert '<svg' in output.with_suffix('.svg').read_text()


def test_plot_adds_requested_boundary_and_loop(tmp_path, contact_file, monkeypatch):
    insulation = tmp_path / 'insulation.tsv'
    insulation.write_text(
        'chrom\tstart\tend\tlog2_insulation_score_50000\tis_boundary_50000\n'
        'chr1\t10000\t20000\t-2\tTrue\n'
    )
    loops = tmp_path / 'calls.bedpe'
    loops.write_text('chr1\t0\t10000\tchr1\t20000\t30000\n')
    savefig = Figure.savefig

    def check_artists(fig, *args, **kwargs):
        # The heatmap and boundary meshes plus two mirrored loop markers.
        assert len(fig.axes[0].collections) == 4
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', check_artists)
    output = tmp_path / 'heatmap'
    _plot(contact_file, output, insulation_path=str(insulation), window_size=50000,
          loops_path=str(loops))
    assert output.with_suffix('.svg').exists()


def test_standalone_tad_overlay_requires_boundary_flags(tmp_path, contact_file):
    insulation = tmp_path / 'insulation.tsv'
    insulation.write_text(
        'chrom\tstart\tend\tlog2_insulation_score_50000\n'
        'chr1\t10000\t20000\t-2\n'
    )
    output = tmp_path / 'heatmap.svg'
    with pytest.raises(ValueError, match='no boundary flags for window 50000 bp'):
        plot_heatmap_with_tad_boundaries(
            mcool_paths=[contact_file], insulation_paths=[str(insulation)],
            chrom='chr1', start=0, end=40000, resolution=10000,
            output_path=str(output), window_size=50000,
        )
    assert not output.exists()


@pytest.mark.parametrize('invalid_during', ['load', 'plot'])
def test_invalid_track_stops_plotting(tmp_path, contact_file, invalid_during):
    track = tmp_path / 'sample.bed'
    kwargs = {'file': str(track)}
    if invalid_during == 'plot':
        track.write_text('chr1\t0\t10000\tfeature\n')
        kwargs['color'] = 'invalid-color'
    output = tmp_path / 'heatmap'
    figures = plt.get_fignums()
    with pytest.raises(ValueError, match=rf'Could not {invalid_during} track .*sample\.bed'):
        _plot(contact_file, output, tracks=[kwargs])
    assert not output.with_suffix('.png').exists()
    assert not output.with_suffix('.svg').exists()
    assert plt.get_fignums() == figures
