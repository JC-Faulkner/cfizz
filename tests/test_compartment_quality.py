"""Scientific correctness and cfizz integration of the local compartment upgrade."""
import json
import logging
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import pytest

from cfizz.analyze import compartment as api
from cfizz.analyze._compartment_quality import cached_gc_track, open_cooler, resolution_label


@pytest.fixture
def maps(tmp_path):
    path = tmp_path / 'sample.mcool'
    rng = np.random.default_rng(8)
    tracks = {}
    for resolution in [25000, 100000]:
        n = 4_000_000 // resolution
        state = np.where((np.arange(n) * resolution // 500000) % 2, 1., -1.)
        row, col = np.triu_indices(n)
        counts = rng.poisson(50 / (1 + abs(row-col)) * (1 + .7 * state[row] * state[col]))
        bins = pd.DataFrame(dict(chrom='chr1', start=np.arange(n)*resolution,
                                 end=(np.arange(n)+1)*resolution))
        pixels = pd.DataFrame(dict(bin1_id=row, bin2_id=col, count=counts))
        uri = f'{path}::resolutions/{resolution}'
        cooler.create_cooler(uri, bins, pixels, mode='w' if resolution == 25000 else 'a')
        c = cooler.Cooler(uri)
        with c.open('r+') as group:
            weight = group['bins'].create_dataset('weight', data=np.ones(n))
            weight.attrs['ignore_diags'] = 2
        tracks[resolution] = bins.assign(gc=.5 + .1*state)
    return path, tracks


@pytest.mark.parametrize('resolution', [25000, 100000])
def test_process_resolution_phase_and_unphased(maps, tmp_path, resolution):
    path, tracks = maps
    out = tmp_path / f'phased-{resolution}'
    phased = api.process_compartment(path, resolution, phasing_track=tracks[resolution],
                                     output_dir=out, dense_threshold=50)
    assert set(phased['compartment']) == {'A-like', 'B-like'}
    assert set(phased['phasing_status']) == {'phased'}
    assert np.mean((phased.E1 > 0) == (tracks[resolution].gc > .5)) > .95
    qc = pd.read_csv(phased.attrs['compartment_qc_path'], sep='\t')
    assert qc.solver_residual_max.max() < 1e-8
    assert qc.backend.iloc[0] == ('sparse' if resolution == 25000 else 'dense')
    params = json.loads((out / f'compartment_parameters.{resolution_label(resolution)}.json').read_text())
    assert params['resolution'] == resolution
    with pytest.warns(UserWarning, match='No phasing'):
        unknown = api.process_compartment(path, resolution, output_dir=tmp_path / 'unphased')
    assert np.isfinite(unknown.E1).all()
    assert unknown.compartment.eq('unassigned').all()
    loaded = api.load_compartment_data(out / f'eigenvector.{resolution_label(resolution)}.tsv', logging.getLogger())
    diff = api.calculate_compartment_diff(loaded, unknown, 'test', logging.getLogger())
    assert diff.compartment_change_test.eq('Unassigned').all()
    # Same protection when the other input is an old four-column table.
    diff = api.calculate_compartment_diff(unknown, loaded.drop(columns='compartment'), 'test', logging.getLogger())
    assert diff.compartment_change_test.eq('Unassigned').all()


def test_cooler_paths_and_resolution(maps, tmp_path):
    path, _ = maps
    assert open_cooler(path, 25000).binsize == 25000
    assert open_cooler(f'{path}::resolutions/100000', 100000).binsize == 100000
    with pytest.raises(ValueError, match='not present'):
        open_cooler(path, 10000)
    with pytest.raises(ValueError, match='differs'):
        open_cooler(f'{path}::resolutions/100000', 25000)
    c = open_cooler(path, 25000)
    root = tmp_path / 'root.cool'
    cooler.create_cooler(str(root), c.bins()[:], c.pixels()[:])
    assert open_cooler(root, 25000).binsize == 25000
    assert resolution_label(2500) == '2.5k' and resolution_label(500) == '500bp'


def test_gc_cache_provenance_axis_and_tampering(tmp_path):
    fasta, cache = tmp_path/'reference.fa', tmp_path/'gc.tsv'
    fasta.write_text('>chr1\nACGTACGT\n')
    bins = pd.DataFrame(dict(chrom=['chr1']*2, start=[0,4], end=[4,8]))
    calls = []
    def calculate(axis, reference):
        calls.append(reference)
        return axis.assign(gc=[.3,.7])
    cached_gc_track(bins, fasta, cache, calculate)
    cached_gc_track(bins, fasta, cache, calculate)
    assert len(calls) == 1
    fasta.write_text('>chr1\nGCGCGCGCGC\n')
    cached_gc_track(bins, fasta, cache, calculate)
    assert len(calls) == 2
    cache.write_text(cache.read_text().replace('0.3','0.9'))
    cached_gc_track(bins, fasta, cache, calculate)
    assert len(calls) == 3
    changed = bins.copy(); changed.loc[1,'end'] = 9
    cached_gc_track(changed, fasta, cache, calculate)
    assert len(calls) == 4
    with pytest.raises(ValueError, match='coordinates'):
        cached_gc_track(bins, fasta, tmp_path/'wrong.tsv', lambda a, p: a.assign(start=[1,5], gc=.5))


def test_assignment_and_strength_finite_only():
    e1 = np.array([-2,-1,0,1,2,np.nan,np.inf])
    labels, orientation = api.assign_compartments(e1)
    assert orientation == 'unknown' and not labels.any()
    labels, orientation = api.assign_compartments(e1, -e1)
    np.testing.assert_array_equal(labels, [1,1,0,-1,-1,0,0])
    rng = np.random.default_rng(7)
    matrix = rng.random((7,7)); matrix += matrix.T; matrix[0,3] = np.nan
    result = api.calculate_compartment_strength(matrix, labels)
    for key, pair in [('avg_within_A',(1,1)), ('avg_within_B',(-1,-1)), ('avg_between',(1,-1))]:
        values = [matrix[i,j] for i in range(7) for j in range(i+1,7)
                  if sorted([labels[i],labels[j]]) == sorted(pair) and np.isfinite(matrix[i,j])]
        assert result[key] == pytest.approx(np.mean(values))


@pytest.mark.parametrize('qrange', [(0,1),(.2,.8)])
def test_saddle_matches_brute_force_and_ignores_nonfinite(qrange):
    rng = np.random.default_rng(91)
    matrix = rng.random((30,30)); matrix[5,:] = np.nan; matrix[6,8] = np.inf
    scores = rng.normal(size=30); scores[[1,2]] = np.nan
    track = pd.DataFrame({'E1':scores})
    actual, original, edges = api.calculate_saddle_matrix(matrix, track, 5, qrange)
    bins = np.digitize(scores, edges[1:-1])
    expected = np.full((5,5),np.nan)
    for a in range(5):
        for b in range(5):
            values = [matrix[i,j] for i in range(30) for j in range(30)
                if bins[i] == a and bins[j] == b and edges[0] <= scores[i] <= edges[-1]
                and edges[0] <= scores[j] <= edges[-1] and np.isfinite(matrix[i,j])]
            if values: expected[a,b] = np.mean(values)
    np.testing.assert_allclose(actual,expected,atol=1e-14)
    np.testing.assert_array_equal(original,scores)
    with pytest.raises(ValueError, match='bin axis'):
        api.calculate_saddle_matrix(matrix[:-1,:-1],track)


def test_legacy_return_and_viz_preserves_missing(tmp_path, monkeypatch):
    result = api.compute_eigenvector(np.eye(10)+1)
    assert isinstance(result,pd.DataFrame) and 'E1' in result
    from cfizz.viz import compartment as viz
    import matplotlib.pyplot as plt
    monkeypatch.setattr(viz,'save_figure',lambda *args, **kwargs: None)
    track = pd.DataFrame({'E1':[-1,np.nan,1]})
    before = track.copy()
    viz.plot_heatmap_with_e1(np.ones((3,3)),track,'chr1',0,75000,str(tmp_path/'plot'))
    pd.testing.assert_frame_equal(track,before)
    plt.close('all')
    with pytest.raises(ValueError, match='bin axis'):
        viz.plot_heatmap_with_e1(np.ones((4,4)),track,'chr1',0,75000,str(tmp_path/'plot'))


def test_differential_regions_do_not_bridge_unassigned_bins():
    frame=pd.DataFrame({'chrom':['chr1']*4,'start':[0,25000,50000,75000],
        'end':[25000,50000,75000,100000],
        'compartment_change_test':['A_to_B','Unassigned','A_to_B','A_to_B']})
    regions=api.merge_diff_regions(frame,'test',min_region_length=1,resolution=25000)
    assert regions[['start','end']].values.tolist()==[[0,25000],[50000,100000]]


@pytest.mark.parametrize('smooth',[False,True])
def test_oe_preserves_partial_terminal_bin_and_selected_expected(maps,tmp_path,smooth):
    from cfizz.analyze.oe import calculate_oe_matrix_cooltools, compute_expected_cooltools
    import cooltools
    source,_=maps
    original=open_cooler(source,25000)
    bins=original.bins()[:][['chrom','start','end']]
    bins.loc[len(bins)-1,'end']-=123
    path=tmp_path/'partial.cool'
    cooler.create_cooler(str(path),bins,original.pixels()[:])
    clr=cooler.Cooler(str(path))
    with clr.open('r+') as group:
        weight=group['bins'].create_dataset('weight',data=np.ones(len(bins)))
        weight.attrs['ignore_diags']=2
    actual,stats=calculate_oe_matrix_cooltools(str(path),'chr1',25000,balance=True,smooth=smooth)
    expected=cooltools.expected_cis(clr,smooth=smooth,aggregate_smoothed=True,smooth_sigma=.1,ignore_diags=2)
    column='balanced.avg.smoothed' if smooth else 'balanced.avg'
    curve=expected[column].to_numpy(copy=True); curve[:2]=np.nan
    matrix=clr.matrix(balance=True)[:]
    distances=np.abs(np.arange(len(bins))[:,None]-np.arange(len(bins)))
    with np.errstate(divide='ignore',invalid='ignore'):
        reference=matrix/curve[distances]
    np.testing.assert_allclose(actual,reference,equal_nan=True)
    assert actual.shape==(160,160) and stats['expected_column']==column
    calculated,n=compute_expected_cooltools(str(path),'chr1',25000,balance=True,smooth=smooth)
    assert n==160
    np.testing.assert_allclose(calculated,curve,equal_nan=True)


def test_full_analysis_uses_phase_labels(maps,tmp_path):
    path,tracks=maps
    result=api.calculate_compartment_analysis(str(path),'chr1',100000,output_dir=tmp_path/'full',
                                             phasing_track=tracks[100000],backend='sparse')
    stats=result['compartment_stats']
    assert stats['n_A_bins']+stats['n_B_bins']==40 and stats['n_unassigned_bins']==0
    assert result['saddle_stats']['mean_aa']==stats['strength_A']


def test_promoted_vector_owns_eigenvalue_phasing_and_labels(tmp_path):
    # The strongest mode is negative. Phase against the second, positive mode.
    n, res = 80, 25000
    bins = pd.DataFrame(dict(chrom='chr1', start=np.arange(n)*res, end=(np.arange(n)+1)*res))
    i, j = np.triu_indices(n)
    a = np.where(np.arange(n) % 4 >= 2, 1, -1)
    b = np.where(np.arange(n) % 10 >= 5, 1, -1)
    counts = 1000 * (1 - .6*a[i]*a[j] + .25*b[i]*b[j]) / (1 + j - i)
    path = tmp_path / 'negative.cool'
    cooler.create_cooler(str(path), bins, pd.DataFrame(
        dict(bin1_id=i, bin2_id=j, count=counts.round().astype(int))))
    clr = open_cooler(path)
    with clr.open('r+') as group:
        weight = group['bins'].create_dataset('weight', data=np.ones(n))
        weight.attrs['ignore_diags'] = 2
    view = api.get_view_df(clr)
    values, vectors = api.compute_eigenvector_cooltools(clr, None, view)
    assert values.eigval1.iloc[0] < 0 < values.eigval2.iloc[0]
    track = bins.assign(value=vectors.E2)
    selected = api.process_compartment(
        path, res, phasing_track=track, eig_select='positive',
        min_phasing_correlation=.95, output_dir=tmp_path,
    )
    exported = pd.read_csv(tmp_path / 'eigenvalues.25k.tsv', sep='\t')
    qc = pd.read_csv(selected.attrs['compartment_qc_path'], sep='\t')
    np.testing.assert_allclose(selected.E1, track.value)
    assert exported.eigval1.iloc[0] == pytest.approx(values.eigval2.iloc[0])
    assert qc.E1_phasing_spearman.iloc[0] == pytest.approx(1)
    assert qc.best_phasing_component.iloc[0] == 'E1'
    assert qc.E1_source.iloc[0] == 'E2'
    assert set(selected.compartment) == {'A-like', 'B-like'}


def test_plot_slice_matches_overlapping_bins_without_shifting_or_truncating(tmp_path):
    from cfizz.viz.compartment import slice_compartment_region

    track = pd.DataFrame(dict(chrom='chr1', start=[0, 100, 200, 300],
                              end=[100, 200, 300, 345], E1=[10, 20, np.nan, 40]))
    path, matrix = tmp_path / 'track.tsv', tmp_path / 'oe.npy'
    track.to_csv(path, sep='\t', index=False)
    values = np.diag([1., 2., 3., 4.])
    np.save(matrix, values)
    args = (path, matrix, 'test', 0, 'chr1', 100, 125, 345, tmp_path, 3)
    result = slice_compartment_region(args)
    assert result['status'] == 'success'
    np.testing.assert_allclose(result['eig_df'].E1, [20, np.nan, 40], equal_nan=True)
    np.testing.assert_array_equal(result['oe_matrix'], values[1:, 1:])
    track.drop(index=2).to_csv(path, sep='\t', index=False)
    result = slice_compartment_region(args)
    assert result['status'] == 'error' and 'bin axis' in result['error']


def test_chromosome_helper_cannot_reuse_another_sources_results(maps, tmp_path):
    from cfizz.viz.compartment import calculate_chromosome_data

    path, _ = maps
    with pytest.warns(UserWarning, match='No phasing'):
        calculate_chromosome_data(path, 'chr1', 100000, None, tmp_path)
    with pytest.raises(ValueError, match='differs'):
        calculate_chromosome_data(f'{path}::resolutions/25000', 'chr1', 100000, None, tmp_path)


def test_compartment_cache_reuse_and_invalidation(maps, tmp_path, monkeypatch):
    path, tracks = maps
    track = tracks[100000].copy()
    view = pd.DataFrame(dict(chrom=["chr1"], start=[100000], end=[3900000], name=["partial"]))
    calls = []
    original = api.compute_eigenvector_cooltools

    def solve(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "compute_eigenvector_cooltools", solve)
    options = dict(phasing_track=track, output_dir=tmp_path, view_df=view, write_qc=False)

    def run(hit=False, **kw):
        before = len(calls)
        df = api.process_compartment(path, 100000, **options, **kw)
        assert df.attrs["compartment_cache_hit"] is hit
        assert len(calls) == before + int(not hit)
        return df

    first = run()
    pd.testing.assert_frame_equal(first, run(hit=True), check_exact=True)
    run(force_recompute=True)
    for name in ["eigenvector", "compartment_qc", "eigenvalues", "compartment_labels"]:
        (tmp_path / f"{name}.100k.tsv").write_text("truncated")
        run()
    (tmp_path / "compartment_parameters.100k.json").write_text("{")
    run()
    track["gc"] = 1 - track.gc
    flipped = run()
    np.testing.assert_allclose(first.E1, -flipped.E1, atol=1e-12)
    view.loc[0, "start"] = 0
    run()
    options["n_eigs"] = 2
    assert "E3" not in run()
    options["solver_tol"] = 1e-8
    run()
    with open_cooler(path, 100000).open("r+") as group:
        group["bins/weight"][2] = np.nan
    changed = run()
    pd.testing.assert_frame_equal(changed, run(hit=True), check_exact=True)
    assert changed.E1.isna().any()


def test_fasta_round_trip_in_cache(maps, tmp_path):
    pytest.importorskip("pysam")
    path, _ = maps
    fasta = tmp_path / "test.fa"
    fasta.write_text(">chr1\n" + "ACG" * 1_333_334 + "\n")
    kwargs = dict(fasta_path=fasta, output_dir=tmp_path)
    fresh = api.process_compartment(path, 100000, **kwargs)
    cached = api.process_compartment(path, 100000, **kwargs)
    assert cached.attrs["compartment_cache_hit"]
    pd.testing.assert_frame_equal(fresh, cached, check_exact=True)
    fasta.touch()
    assert not api.process_compartment(path, 100000, **kwargs).attrs["compartment_cache_hit"]


@pytest.mark.parametrize("resolution", [25_000, 100_000])
def test_automatic_arm_split_uses_bin_edges(maps, tmp_path, resolution):
    path, tracks = maps
    cyto = tmp_path / "cytoBand.txt"
    cyto.write_text("chr1\t1900000\t2150000\tp1\tacen\nchr1\t2150000\t4000000\tq1\tgneg\n")
    clr = open_cooler(path, resolution)
    cut = 2_025_000 if resolution == 25_000 else 2_100_000
    view = api.build_arm_view_df(clr, cyto, min_arm_bins=10)
    assert view["start"].tolist() == [0, cut]
    assert view["end"].tolist() == [cut, 4_000_000]
    result = api.process_compartment(
        path, resolution, view="arm", cytoband_file=cyto, min_arm_bins=10,
        phasing_track=tracks[resolution], output_dir=tmp_path,
    )
    pd.testing.assert_frame_equal(result[["chrom", "start", "end"]],
                                  clr.bins()[:][["chrom", "start", "end"]])
    qc = pd.read_table(result.attrs["compartment_qc_path"])
    assert qc["name"].tolist() == ["chr1_p", "chr1_q"]
    assert qc["n_bins"].sum() == len(result)
    view.loc[0, "end"] = view.loc[1, "start"] = cut - 1
    with pytest.raises(ValueError, match="bin edges"):
        api.process_compartment(path, resolution, view_df=view,
                                phasing_track=tracks[resolution], output_dir=tmp_path)


def test_arm_minimum_uses_selected_weights(maps, tmp_path):
    path, _ = maps
    clr = open_cooler(path, 100_000)
    cyto = tmp_path / "cytoBand.txt"
    cyto.write_text("chr1\t0\t4000000\tp1\tacen\n")
    weights = np.ones(40)
    weights[19] = np.nan
    with clr.open("r+") as group:
        group["bins"].create_dataset("alt", data=weights)
    assert len(api.build_arm_view_df(clr, cyto, min_arm_bins=20)) == 2
    view = api.build_arm_view_df(clr, cyto, min_arm_bins=20, clr_weight_name="alt")
    assert view["name"].tolist() == ["chr1"]


@pytest.mark.parametrize("signal, expected", [
    ([1., -1.], (1, 1, .5)),
    ([1., -1., 1.], (2, 1, 1 / 3)),
    ([1.], (1, 0, 1.)),
    ([-1., 0., 0., 1.], (1, 1, .5)),
    ([-1., np.nan, -1.], (0, 2, 1 / 3)),
    ([0., 0., 0.], (0, 0, 0.)),
    ([-1.] * 12, (0, 1, 1.)),
])
def test_qc_blocks_respect_signs_gaps_and_full_bin_width(signal, expected):
    start = np.arange(len(signal)) * 10
    table = pd.DataFrame(dict(chrom="chr1", start=start, end=start + 10, E1=signal))
    view = pd.DataFrame([dict(chrom="chr1", start=0, end=10 * len(signal), name="chr1")])
    track = table[["chrom", "start", "end"]].assign(gc=.5)
    qc = api.compartment_qc(table, track, centromere_positions={}, view_df=view).iloc[0]
    assert (qc.start, qc.end) == (0, 10 * len(signal))
    assert (qc.n_A_blocks, qc.n_B_blocks, qc.max_block_frac) == pytest.approx(expected)
    assert np.isnan(qc.gc_corr)


def test_qc_uses_genomic_width_including_short_terminal_bin():
    table = pd.DataFrame(dict(chrom="chr1", start=[0, 10, 20], end=[10, 20, 24],
                              E1=[-1., -1., 1.]))
    view = pd.DataFrame([dict(chrom="chr1", start=0, end=24, name="chr1")])
    row = api.compartment_qc(table, centromere_positions={}, view_df=view).iloc[0]
    assert row.max_block_frac == pytest.approx(20 / 24)
    assert row.end == 24


def test_old_qc_cache_recomputed(maps, tmp_path):
    path, tracks = maps
    options = dict(output_dir=tmp_path, phasing_track=tracks[100_000], write_qc=True)
    api.process_compartment(path, 100_000, **options)
    manifest = tmp_path / "compartment_parameters.100k.json"
    old = json.loads(manifest.read_text())
    old["cache_schema"] = 1
    manifest.write_text(json.dumps(old))
    fresh = api.process_compartment(path, 100_000, **options)
    assert not fresh.attrs["compartment_cache_hit"]
    cached = api.process_compartment(path, 100_000, **options)
    assert cached.attrs["compartment_cache_hit"]
    pd.testing.assert_frame_equal(cached, fresh, check_exact=True)
