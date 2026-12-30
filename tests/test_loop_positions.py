import numpy as np
import pytest
from matplotlib.figure import Figure

from cfizz.api.integrated.heatmap_tracks import (
    _add_loops_to_heatmap_45deg,
    _plot_rotated_heatmap,
)


@pytest.mark.parametrize('flip_vertical', [False, True])
def test_rotated_loop_stays_at_bedpe_anchor_centers(tmp_path, flip_vertical):
    loops = tmp_path / 'calls.bedpe'
    loops.write_text('chr1\t101000\t103000\tchr1\t123000\t129000\n')
    matrix = np.ones((6, 6))
    # The called loop spans bins 0 and 2, next to a much stronger contact.
    matrix[1, 3] = matrix[3, 1] = 1000
    ax = Figure().subplots()
    _plot_rotated_heatmap(
        ax, matrix, start=100000, end=160000, resolution=10000,
        flip_vertical=flip_vertical,
    )
    _add_loops_to_heatmap_45deg(
        ax, str(loops), matrix, start=100000, resolution=10000, chrom='chr1',
        flip_vertical=flip_vertical,
    )

    markers = np.vstack([artist.get_offsets() for artist in ax.collections[1:]])
    np.testing.assert_array_equal(markers, [[114000, 24000], [114000, -24000]])
    bottom, top = ax.get_ylim()
    visible = markers[(markers[:, 1] >= bottom) & (markers[:, 1] <= top)]
    np.testing.assert_array_equal(visible, [[114000, -24000 if flip_vertical else 24000]])


def test_rotated_loop_skips_anchors_outside_matrix_range(tmp_path):
    loops = tmp_path / 'calls.bedpe'
    loops.write_text(
        'chr1\t89000\t91000\tchr1\t123000\t129000\n'
        'chr1\t101000\t103000\tchr1\t159000\t161000\n'
        'chr1\t101000\t103000\tchr2\t123000\t129000\n'
    )
    ax = Figure().subplots()
    _add_loops_to_heatmap_45deg(
        ax, str(loops), np.ones((6, 6)), start=100000, resolution=10000, chrom='chr1',
    )
    assert len(ax.collections) == 0
