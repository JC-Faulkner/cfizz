"""Regression checks for Cooler 0.12 paths and native cooltools integration."""
import cooler
import cooltools
import numpy as np
import pandas as pd
import pytest

from cfizz.io.cooler import CoolerReader, list_resolutions, open_cooler
from cfizz.io.insulation import compute_insulation_from_cooler, get_available_chroms
from cfizz.analyze.oe import compute_expected_cis_dataframe
from cfizz.viz.pileup import cooltools_tad_pileup


def _reduce_native_stack(stack, reducer):
    if reducer is np.nansum:
        return reducer(stack, axis=0)

    valid_pixels = (~np.isnan(stack)).any(axis=0)
    result = np.full(stack.shape[1:], np.nan)
    if valid_pixels.any():
        result[valid_pixels] = reducer(stack[:, valid_pixels], axis=0)
    return result


@pytest.fixture
def contact_files(tmp_path):
    # A nonstandard filename ensures detection uses HDF5 groups, not suffixes.
    multi = tmp_path / 'contacts.h5'
    root = tmp_path / 'single.cool'
    for res in (100000, 25000):
        n = 4_000_000 // res
        bins = pd.DataFrame({'chrom': 'chr1', 'start': np.arange(n)*res,
                             'end': (np.arange(n)+1)*res})
        i, j = np.triu_indices(n)
        pixels = pd.DataFrame({'bin1_id': i, 'bin2_id': j,
                               'count': (100/(1+j-i)).astype(int)+1})
        uri = f'{multi}::resolutions/{res}'
        cooler.create_cooler(uri, bins, pixels, mode='w' if res == 100000 else 'a')
        paths = [uri]
        if res == 100000:
            cooler.create_cooler(str(root), bins, pixels)
            paths.append(str(root))
        for path in paths:
            with cooler.Cooler(path).open('r+') as handle:
                weights = handle['bins'].create_dataset('weight', data=np.ones(n))
                weights.attrs['ignore_diags'] = 2
    return multi, root


@pytest.mark.parametrize('kind', ['mcool', 'uri', 'root'])
def test_reader_and_resolution_listing(contact_files, kind):
    multi, root = contact_files
    path = {'mcool':multi,'uri':f'{multi}::resolutions/100000','root':root}[kind]
    reader = CoolerReader(path, 100000)
    expected = [100000] if kind == 'root' else [25000,100000]
    assert reader.resolutions == list_resolutions(path) == expected
    assert reader.is_mcool == (kind != 'root')
    assert reader.binsize == 100000
    assert reader.fetch('chr1',0,1000000).shape == (10,10)


def test_default_resolution_and_validation(contact_files):
    multi, root = contact_files
    assert CoolerReader(multi).binsize == 25000
    assert CoolerReader(f'{multi}::resolutions/100000').binsize == 100000
    assert CoolerReader(root).binsize == 100000
    with pytest.raises(ValueError,match='differs'):
        CoolerReader(f'{multi}::resolutions/25000',100000)
    with pytest.raises(ValueError,match='not present'):
        CoolerReader(multi,50000)
    for value in (0, -1, True, 25000.0):
        with pytest.raises(ValueError,match='positive integer'):
            open_cooler(multi,value)


@pytest.mark.parametrize('balance', [False, True])
def test_decay_matches_native_expected(contact_files, balance):
    from cfizz.analyze.distance import compute_distance_decay_per_sample

    multi, root = contact_files
    path = f'{multi}::resolutions/100000' if balance else root
    clr = open_cooler(path, 100000)
    with clr.open('r+') as group:
        group['bins/weight'][:] = np.linspace(.2, 2, 40)
    expected = cooltools.expected_cis(
        clr, nproc=1, clr_weight_name='weight' if balance else None
    )
    col = 'balanced.avg' if balance else 'count.avg'
    expected = expected.loc[expected.dist > 0].dropna(subset=[col])
    data, _, fits = compute_distance_decay_per_sample(
        {'demo': path}, resolution=100000, nproc=1, balance=balance
    )
    for suffix, key in [('', 'normalized_count'), ('.smoothed', 'normalized_count_smoothed')]:
        np.testing.assert_allclose(data['demo'][key], expected[col + suffix] / expected[col].sum())
    assert np.isfinite(fits['demo']['alpha_smoothed'])


def test_oe_cache_checks_balance_source_and_contents(contact_files, tmp_path, monkeypatch):
    from cfizz.analyze import oe

    multi, root = contact_files
    with open_cooler(multi, 100000).open('r+') as group:
        group['bins/weight'][:] = np.linspace(.2, 2, 40)

    def compute(path, balance):
        return oe.load_or_compute_oe_matrix(
            path, 'chr1', 100000, tmp_path, sample_name='test', balance=balance
        )

    raw, _ = compute(str(multi), False)
    balanced, meta = compute(str(multi), True)
    assert meta['balance'] is True
    assert not np.allclose(raw, balanced, equal_nan=True)
    with monkeypatch.context() as m:
        m.setattr(oe, 'calculate_oe_matrix_cooltools', lambda **kw: pytest.fail('cache miss'))
        cached, _ = compute(f'{multi}::/resolutions/100000', True)
        np.testing.assert_allclose(cached, balanced, rtol=1e-6, equal_nan=True)

    other, _ = compute(root, True)
    np.testing.assert_allclose(other, raw, equal_nan=True)
    with open_cooler(root).open('r+') as group:
        group['bins/weight'][:] = np.linspace(.2, 2, 40)
    updated, _ = compute(root, True)
    np.testing.assert_allclose(updated, balanced, equal_nan=True)
    np.save(oe.get_npy_cache_path(tmp_path, 'test', 'chr1', 100000), np.zeros_like(updated))
    repaired, _ = compute(root, True)
    np.testing.assert_allclose(repaired, balanced, equal_nan=True)
    with pytest.raises(ValueError, match='differs'):
        compute(f'{multi}::resolutions/25000', True)


@pytest.mark.parametrize('resolution, label', [(500, '500bp'), (2500, '2.5k'),
                                              (1000000, '1M'), (1500000, '1500k')])
def test_compartment_output_paths_are_exact(resolution, label):
    from cfizz.analyze.oe import get_npy_cache_path
    from cfizz.io import paths, paths_helpers

    for api in (paths, paths_helpers):
        files = api.compartment('S', 'out', 'chr1', resolution)
        assert files['eig_tsv'] == f'out/eigenvector.S.{label}.tsv'
        assert files['oe_npy'] == f'out/S_chr1_{label}.oe.npy'
        assert get_npy_cache_path('out', 'S', 'chr1', resolution) == files['oe_npy']


@pytest.mark.parametrize('kind', ['mcool', 'uri', 'root'])
def test_analysis_wrappers_match_native_cooltools(contact_files, kind):
    multi, root = contact_files
    path = {'mcool':multi,'uri':f'{multi}::resolutions/100000','root':root}[kind]
    clr = cooler.Cooler(f'{multi}::resolutions/100000')
    actual = compute_expected_cis_dataframe(path,100000,nproc=1,smooth=False)
    expected = cooltools.expected_cis(clr,nproc=1,smooth=False,ignore_diags=2)
    pd.testing.assert_frame_equal(actual,expected)
    actual = compute_insulation_from_cooler(path,100000,[500000],nproc=1)
    expected = cooltools.insulation(clr,[500000],nproc=1,ignore_diags=2)
    pd.testing.assert_frame_equal(actual,expected)
    assert get_available_chroms(path,100000)==['chr1']


@pytest.mark.parametrize('normalized', [False,True])
@pytest.mark.parametrize('balance', [False,True])
def test_pileup_keeps_native_snippers_and_named_views(contact_files, normalized, balance):
    from cooltools.api.snipping import CoolerSnipper, ObsExpSnipper, ExpectedSnipper
    for cls in (CoolerSnipper,ObsExpSnipper,ExpectedSnipper):
        assert cls.select.__module__ == 'cooltools.api.snipping'
    clr = open_cooler(contact_files[0],100000)
    view = pd.DataFrame({'chrom':['chr1'],'start':[500000],'end':[3500000],'name':['chr1-arm']})
    features = pd.DataFrame({'chrom':['chr1','chr1'],'start':[1500000,2500000],'end':[1500001,2500001]})
    weight = 'weight' if balance else None
    expected = cooltools.expected_cis(clr,view_df=view,nproc=1,clr_weight_name=weight) if normalized else None
    native = cooltools.pileup(clr,features,view_df=view,expected_df=expected,flank=300000,nproc=1,
                             clr_weight_name=weight,expected_value_col='balanced.avg' if balance else 'count.avg')
    actual = cooltools_tad_pileup(clr,features,view_df=view,expected_df=expected,flank=300000,nproc=1,
                                clr_weight_name=weight)
    # Preserve cfizz's existing even-sized output contract during this API fix.
    np.testing.assert_allclose(actual, _reduce_native_stack(native[:, :6, :6], np.nanmean),
                               equal_nan=True)
    with pytest.raises(ValueError,match='at least one feature'):
        cooltools_tad_pileup(clr,features.iloc[:0],view_df=view,flank=300000,nproc=1)


@pytest.mark.parametrize('method,balance', [('mean',True),('sum',True),('mean',False)])
def test_multi_oe_plot_honors_aggregation(contact_files, tmp_path, monkeypatch, method, balance):
    import matplotlib.pyplot as plt
    from cfizz.viz import pileup as api
    clr = open_cooler(contact_files[0],100000)
    weight = 'weight' if balance else None
    expected = cooltools.expected_cis(clr,nproc=1,clr_weight_name=weight)
    features = pd.DataFrame({'chrom':['chr1','chr1'],'start':[1500000,2500000],'end':[1500001,2500001]})
    native = cooltools.pileup(clr,features,expected_df=expected,flank=300000,nproc=1,
        clr_weight_name=weight,expected_value_col='balanced.avg' if balance else 'count.avg')
    reducer = np.nanmean if method == 'mean' else np.nansum
    oracle = _reduce_native_stack(native[:, :6, :6], reducer)
    captured=[]
    monkeypatch.setattr(api,'save_figure_multi_format',lambda fig,*a,**k: captured.append(fig.axes[0].images[0].get_array().filled(np.nan)))
    try:
        api.plot_multi_tad_boundary_pileup([clr.uri],[features],str(tmp_path/'plot'),
            resolution=100000,flank=300000,expected_df=expected,method=method,balance=balance,
            n_processes=1,color_scale='linear',vmin=0,vmax=10,batch_size=1)
        np.testing.assert_allclose(captured[0],oracle,equal_nan=True)
    finally:
        plt.close('all')


@pytest.mark.parametrize('reverse_anchors', [False, True])
def test_apa_accepts_raw_expected(contact_files, tmp_path, monkeypatch, reverse_anchors):
    import matplotlib.pyplot as plt
    from cfizz.viz import layout
    from cfizz.api.integrated.apa_pileup import compute_apa_oe_pileup_single
    clr = open_cooler(contact_files[0],100000)
    with clr.open('r+') as group:
        offset = group['indexes/bin1_offset'][10]
        group['pixels/count'][offset + 15] = 1000
    expected = cooltools.expected_cis(clr,nproc=1,clr_weight_name=None)
    features = pd.DataFrame({'chrom1':['chr1'],'start1':[1000000],'end1':[1000001],
                             'chrom2':['chr1'],'start2':[2500000],'end2':[2500001]})
    path=tmp_path/'loops.bedpe'
    bedpe = features.iloc[:, [3, 4, 5, 0, 1, 2]] if reverse_anchors else features
    bedpe.to_csv(path,sep='\t',header=False,index=False)
    native=cooltools.pileup(clr,features,expected_df=expected,flank=300000,nproc=1,
                           clr_weight_name=None,expected_value_col='count.avg')
    captured=[]
    monkeypatch.setattr(layout,'save_figure_multi_format',lambda fig,*a,**k: captured.append(fig.axes[0].images[0].get_array().filled(np.nan)))
    try:
        compute_apa_oe_pileup_single(clr.uri,str(path),expected,str(tmp_path/'apa'),
                                   resolution=100000,flank=300000,balance=False,color_scale='linear')
        np.testing.assert_allclose(captured[0],np.nanmean(native,axis=0),equal_nan=True)
    finally:
        plt.close('all')


@pytest.mark.parametrize("method,reducer", [("mean", np.nanmean), ("sum", np.nansum),
                                             ("median", np.nanmedian)])
@pytest.mark.parametrize("paired", [False, True])
def test_batched_pileup_matches_native(contact_files, method, reducer, paired, monkeypatch):
    from cfizz.analyze._pileup import aggregate_pileup
    from cfizz.analyze.compartment import get_view_df
    clr = open_cooler(contact_files[0], 100000)
    x = np.array([0, 1500000, 2100000, 2400000, 2700000])
    features = pd.DataFrame(dict(chrom="chr1", start=x, end=x+1), index=[9, 8, 2, 4, 6])
    if paired:
        right = features.assign(start=x+1000000, end=x+1000001)
        features = pd.concat([features.add_suffix("1"), right.add_suffix("2")], axis=1)
    kwargs = dict(view_df=get_view_df(clr), expected_df=cooltools.expected_cis(clr, nproc=1),
                  flank=300000, clr_weight_name="weight", nproc=1)
    native = cooltools.pileup
    oracle = _reduce_native_stack(native(clr, features.reset_index(drop=True), **kwargs), reducer)
    calls = []

    def observe(**opts):
        calls.append(len(opts["features_df"]))
        return native(**opts)

    monkeypatch.setattr(cooltools, "pileup", observe)
    actual = aggregate_pileup(clr, features, method=method, batch_size=2, **kwargs)
    np.testing.assert_allclose(actual, oracle, equal_nan=True, atol=1e-12)
    assert calls == ([5] if method == "median" else [2, 2, 1])
    for invalid in (False, -1, 0, 2.5):
        with pytest.raises(ValueError, match="batch_size"):
            aggregate_pileup(clr, features, method=method, batch_size=invalid, **kwargs)


def test_mapped_oe_windows_and_reductions(tmp_path):
    from cfizz.analyze._pileup import reduce_batches
    from cfizz.viz.pileup import _npy_snippets, extract_snippets_from_npy
    matrix = np.arange(400, dtype=float).reshape(20, 20)
    matrix[3:6, 3:6] = np.nan
    file = tmp_path / "oe.npy"
    np.save(file, matrix)
    x = np.array([1, 4, 5, 8, 19]) * 1000 + 2000
    features = pd.DataFrame(dict(chrom="chr1", start=x, end=x+1))
    args = file, features, 2000, 1000, 2000
    stack = extract_snippets_from_npy(*args)
    np.testing.assert_array_equal(stack, np.stack([matrix[i-2:i+2, i-2:i+2] for i in [4, 5, 8]], axis=2))
    for method in ("mean", "sum", "median"):
        windows = (w[None, ...] for w in _npy_snippets(*args))
        np.testing.assert_allclose(reduce_batches(windows, method),
                                   getattr(np, "nan" + method)(stack, axis=2), equal_nan=True)


def test_heatmaps_keep_partial_bins_and_check_resolution(contact_files):
    from cfizz.viz.heatmap import read_matrix_from_cooler
    multi, root = contact_files
    for path in (multi, root, f"{multi}::/resolutions/100000"):
        observed = read_matrix_from_cooler(path, 100000, "chr1", 99000, 200001)
        expected = open_cooler(path, 100000).matrix(balance=False)[:3, :3]
        np.testing.assert_array_equal(observed, expected)
    assert read_matrix_from_cooler(root, 25000, "chr1", 0, None) is None
    assert read_matrix_from_cooler(root, 100000, "chr1", 10, 10) is None


def test_loop_caller_uses_selected_group_and_requires_new_output(contact_files, tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    from cfizz.analyze.loop import process_loops
    from cfizz.io.paths import loop
    import shutil
    multi, root = contact_files
    caller = tmp_path / "pyHICCUPS"
    caller.touch()
    monkeypatch.setattr(shutil, "which", lambda _: str(caller))
    calls = []

    def fake(cmd, check):
        assert check
        calls.append(cmd[cmd.index("-p") + 1])
        Path(cmd[cmd.index("-O") + 1]).write_text("complete")

    monkeypatch.setattr(subprocess, "run", fake)
    for source in [root, multi, f"{multi}::/resolutions/100000"]:
        output = Path(process_loops(source, 100000, tmp_path))
        assert output.read_text() == "complete"
        assert calls[-1] == open_cooler(source, 100000).uri
    assert output.name == "contacts.100k.loops.txt"
    assert loop("test", tmp_path, 2500)["loops_txt"].endswith("test.2.5k.loops.txt")
    with pytest.raises(ValueError, match="differs"):
        process_loops(root, 25000, tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="no output"):
        process_loops(multi, 100000, tmp_path)
    assert output.read_text() == "complete"


@pytest.mark.parametrize("workers", [1, 2])
def test_rectangular_apa_matches_direct_slices(contact_files, tmp_path, workers):
    from cfizz.api.integrated.apa_pileup import analyze_apa, calculate_multi_apa
    clr = open_cooler(contact_files[0], 100000)
    raw = clr.matrix(balance=False)[:]
    pairs = [(3, 14), (5, 17), (7, 22), (24, 6), (10, 33)]
    loops = tmp_path / "loops.bedpe"
    loops.write_text("".join(f"chr1\t{x*100000}\t{x*100000+1}\tchr1\t{y*100000}\t{y*100000+1}\n"
                             for x, y in pairs + [(0, 20), (10, 39)]))
    averages, scores, names, counts = calculate_multi_apa(
        [clr.uri], [loops], window=2, min_distance=5, resolution=100000,
        balance=False, n_processes=workers)
    assert counts == [5] and names == ["contacts"]
    snippets = np.stack([raw[x-2:x+3, y-2:y+3] for x, y in map(sorted, pairs)])
    means = snippets.mean(axis=(1, 2))
    lo, hi = np.percentile(means, [1, 99])
    kept = snippets[(means > lo) & (means < hi)]
    np.testing.assert_allclose(averages[0], kept.mean(axis=0))
    for method in ("mean", "median", "sum"):
        result = analyze_apa(list(snippets), window=2, method=method)
        np.testing.assert_allclose(result[0], getattr(np, method)(kept, axis=0))
    np.testing.assert_array_equal(analyze_apa([snippets[0]], window=2)[0], snippets[0])


def test_hiccups_script_on_injected_peaks(tmp_path, monkeypatch):
    """The real optional executable must work with current statsmodels."""
    from pathlib import Path
    from cfizz.analyze.loop import process_loops
    peaks_package = pytest.importorskip("hicpeaks")
    pytest.importorskip("statsmodels")
    if peaks_package.__version__ == "0.3.9+cfizz.1":
        import hicpeaks.callers
        monkeypatch.setenv("PYTHONWARNINGS", "error::FutureWarning")
    path = tmp_path / "peaks.cool"
    n, res = 300, 100000
    bins = pd.DataFrame(dict(chrom="chr1", start=np.arange(n)*res, end=(np.arange(n)+1)*res))
    i, j = np.triu_indices(n)
    count = np.random.default_rng(224).poisson(500 / (1 + j - i) + 3)
    peaks = {(40, 70), (40, 100), (70, 100), (140, 170), (140, 200), (170, 200)}
    for x, y in peaks:
        count[(i == x) & (j == y)] = 2000
    cooler.create_cooler(str(path), bins, pd.DataFrame(dict(bin1_id=i, bin2_id=j, count=count)))
    with cooler.Cooler(str(path)).open("r+") as group:
        group["bins"].create_dataset("weight", data=np.ones(n))
    result = Path(process_loops(path, res, tmp_path, only_anchors=False))
    assert result.stat().st_size > 0
    rows = pd.read_csv(result, sep="\t", header=None)
    observed = set(zip(rows[1] // res, rows[4] // res))
    assert peaks.issubset(observed)


@pytest.mark.filterwarnings("error::PendingDeprecationWarning")
def test_ratio_colormap_uses_requested_missing_color():
    from matplotlib.colors import LinearSegmentedColormap, to_rgba
    from cfizz.viz import layout, plot_style

    masked = np.ma.array([0.25], mask=[True])
    for setup in (layout.setup_ratio_colormap, plot_style.setup_ratio_colormap):
        default = setup()
        assert isinstance(default, LinearSegmentedColormap)
        assert default.name == "custom_coolwarm"
        np.testing.assert_allclose(default(0.0), to_rgba("blue"))
        np.testing.assert_allclose(default(masked)[0], to_rgba("#EEEEEE"))

        custom = setup(["black", "yellow"], "#12345680", "test")
        assert custom.name == "test"
        np.testing.assert_allclose(custom(1.0), to_rgba("yellow"))
        np.testing.assert_allclose(custom(masked)[0], to_rgba("#12345680"))
        np.testing.assert_allclose(custom(np.nan), to_rgba("#12345680"))


def test_saddle_group_and_cache_identity(contact_files, tmp_path, monkeypatch):
    from cfizz.api.integrated import saddle_plot as api
    multi, root = contact_files
    bins = open_cooler(root, 100000).bins()[:]
    track = tmp_path / "e1.tsv"
    bins.assign(E1=np.linspace(-1, 1, len(bins))).to_csv(track, sep="\t", index=False)
    cache = tmp_path / "saddle"

    def run(path):
        return api.process_saddle_sample((path, track, "s", 0, cache, 5, "cis", 1))

    fresh = run(multi)
    assert fresh["status"] == "success", fresh
    assert np.isfinite(fresh["saddledata"]).any()
    with monkeypatch.context() as patch:
        patch.setattr(api, "calculate_saddle_matrix", lambda **kw: pytest.fail("cache miss"))
        hit = run(f"{multi}::/resolutions/100000")
        np.testing.assert_array_equal(hit["saddledata"], fresh["saddledata"])
        assert run(f"{multi}::/resolutions/25000")["status"] == "error"
    assert run(root)["status"] == "success"
    assert len(list(cache.glob("saddle-*.npz"))) == 2
    api.clear_saddle_cache(cache)
    assert not list(cache.glob("saddle-*.npz"))


@pytest.mark.parametrize("valid_first_track", [False, True])
def test_multi_saddle_reports_failed_samples(contact_files, tmp_path, valid_first_track):
    from cfizz.api.integrated.saddle_plot import generate_multi_saddle

    multi, root = contact_files
    bins = open_cooler(root, 100000).bins()[:]
    missing_e1 = tmp_path / "missing-e1.tsv"
    bins.to_csv(missing_e1, sep="\t", index=False)
    first_track = missing_e1
    if valid_first_track:
        first_track = tmp_path / "e1.tsv"
        bins.assign(E1=np.linspace(-1, 1, len(bins))).to_csv(first_track, sep="\t", index=False)

    output_prefix = tmp_path / "multi_saddle_plot"
    png = output_prefix.with_suffix(".png")
    svg = output_prefix.with_suffix(".svg")
    png.write_bytes(b"existing PNG")
    svg.write_bytes(b"existing SVG")
    result = generate_multi_saddle(
        [multi, root], [first_track, missing_e1], tmp_path, ["first", "second"],
        cache_dir=tmp_path / "cache", n_bins=5, max_workers=1, nproc=1,
    )

    assert result["status"] == "error"
    assert result["output_prefix"] == str(output_prefix)
    assert [sample["sample_name"] for sample in result["results"]] == ["first", "second"]
    assert result["results"][0]["status"] == ("success" if valid_first_track else "error")
    assert result["results"][1]["status"] == "error"
    assert "second" in result["error"]
    assert result["results"][1]["error"] in result["error"]
    if not valid_first_track:
        assert "first" in result["error"]
    assert png.read_bytes() == b"existing PNG"
    assert svg.read_bytes() == b"existing SVG"


@pytest.mark.parametrize("input_sizes", [(0, 0, 0), (2, 1, 1), (1, 2, 1), (1, 1, 2)])
def test_multi_saddle_rejects_empty_or_mismatched_inputs(tmp_path, input_sizes):
    from cfizz.api.integrated.saddle_plot import generate_multi_saddle

    n_contacts, n_tracks, n_names = input_sizes
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / "cache"
    result = generate_multi_saddle(
        ["contacts.cool"] * n_contacts, ["e1.tsv"] * n_tracks, output_dir,
        ["sample"] * n_names, cache_dir=cache_dir, max_workers=1, nproc=1,
    )

    assert result["status"] == "error"
    assert result["output_prefix"] == str(output_dir / "multi_saddle_plot")
    assert result["results"] == []
    for field, count in zip(("cool_files", "eigenvector_files", "sample_names"), input_sizes):
        assert f"{field}={count}" in result["error"]
    assert not output_dir.exists()
    assert not cache_dir.exists()


def test_single_raw_tad_plot_uses_unbalanced_counts(contact_files, monkeypatch, tmp_path):
    from cfizz.viz import pileup as api
    clr = open_cooler(contact_files[0], 100000)
    with clr.open("r+") as group:
        group["bins/weight"][:] = 0.5
    features = pd.DataFrame(dict(chrom=["chr1"], start=[1200000], end=[1200001]))
    observed = []
    monkeypatch.setattr(api, "plot_pileup_heatmap", lambda **kw: observed.append(kw["matrix"]))
    api.analyze_tad_boundary_pileup(clr.uri, features, str(tmp_path / "plot"),
                                    resolution=100000, flank=300000, balance=False, batch_size=1)
    native = cooltools.pileup(clr, features, flank=300000, clr_weight_name=None, nproc=1)
    np.testing.assert_allclose(observed[0], native[0, :6, :6], equal_nan=True)


def test_tad_uri_uses_same_names_as_file(contact_files, tmp_path):
    from cfizz.analyze.tad import process_tads
    from cfizz.io import paths, paths_helpers

    path = f"{contact_files[0]}::/resolutions/25000"
    process_tads(path, 25000, [125000], str(tmp_path), nproc=1)
    for module in (paths, paths_helpers):
        names = module.tad("sample", tmp_path, 25000, [125000], mcool_path=path)
        assert names["basename"] == "contacts"
        for file in (names["insulation_tsv"], names["boundaries_tsv"](125000)):
            assert (tmp_path / file).exists()


@pytest.mark.parametrize('method', ['Otsu', 'Li'])
def test_tad_threshold_and_window_exports_match_cooltools(tmp_path, method):
    from cfizz.analyze.tad import extract_tads, identify_boundaries, process_tads
    from cfizz.io import paths

    resolution = 500
    windows = [2000, 2500]
    starts = np.arange(100) * resolution
    bins = pd.DataFrame(dict(chrom='chr1', start=starts, end=starts + resolution, weight=1.0))
    row, col = np.triu_indices(len(bins))
    # Give block boundaries different insulation strengths and avoid tied valleys.
    rng = np.random.default_rng(12)
    count = (1000 / (1 + col - row) + rng.integers(0, 50, len(row))).astype(int)
    crosses_boundary = row // 10 != col // 10
    count[crosses_boundary] //= np.array([2, 3, 8, 4, 10])[row[crosses_boundary] // 10 % 5]
    path = str(tmp_path / 'contacts.cool')
    cooler.create_cooler(path, bins, pd.DataFrame(dict(bin1_id=row, bin2_id=col, count=count)))

    native = cooltools.insulation(cooler.Cooler(path), windows, ignore_diags=2, threshold=method)
    kwargs = {} if method == 'Otsu' else {'threshold_method': 'li'}
    boundaries, tads = process_tads(path, resolution, windows, tmp_path, **kwargs)
    files = paths.tad('contacts', tmp_path, resolution, windows)
    saved_insulation = pd.read_csv(files['insulation_tsv'], sep='\t')
    for window, label in zip(windows, ['2kb', '2500bp']):
        flag = f'is_boundary_{window}'
        pd.testing.assert_series_equal(saved_insulation[flag], native[flag].reset_index(drop=True))
        called = native[native[flag]]
        pd.testing.assert_frame_equal(boundaries[window], called)
        fallback = identify_boundaries(native.drop(columns=flag), window, method)
        pd.testing.assert_frame_equal(fallback, called.drop(columns=flag))
        pd.testing.assert_frame_equal(tads[window], extract_tads(native, window))

        for kind, result in [('boundaries', boundaries), ('tads', tads)]:
            filename = files[f'{kind}_tsv'](window)
            assert filename.endswith(f'.{label}.{kind}.tsv')
            saved = pd.read_csv(filename, sep='\t')
            coordinate_cols = ['chrom', 'start', 'end']
            coordinates = result[window][coordinate_cols].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                saved[coordinate_cols], coordinates, check_dtype=False, check_categorical=False,
            )


def test_tad_invalid_threshold_creates_no_exports(tmp_path):
    from cfizz.analyze.tad import process_tads

    output = tmp_path / 'results'
    with pytest.raises(ValueError, match='threshold_method'):
        process_tads('absent.cool', 500, [2500], output, threshold_method='unknown')
    assert not output.exists()


def test_trans_saddle_matches_cooltools(tmp_path):
    from cfizz.api.integrated.saddle_plot import calculate_saddle_matrix
    bins = pd.DataFrame(dict(chrom=np.repeat(["chr1", "chr2"], 40),
                             start=np.tile(np.arange(40) * 100000, 2)))
    bins["end"] = bins.start + 100000
    row, col = np.triu_indices(80)
    pixels = pd.DataFrame(dict(bin1_id=row, bin2_id=col, count=(row+col) % 13 + 1))
    path = str(tmp_path / "two.cool")
    cooler.create_cooler(path, bins.assign(weight=1.0), pixels)
    clr = cooler.Cooler(path)
    track = bins.assign(E1=np.tile(np.linspace(-1, 1, 40), 2))
    expected = cooltools.expected_trans(clr, nproc=1)
    oracle = cooltools.saddle(clr, expected, track, "trans", n_bins=5, qrange=(.075, .975))
    observed = calculate_saddle_matrix(clr, track, 5, contact_type="trans", nproc=1)
    assert observed[1].sum() > 0
    for a, b in zip(observed, oracle):
        np.testing.assert_allclose(a, b, equal_nan=True)


def test_public_quick_plot_renders_contact_map(contact_files, tmp_path):
    from cfizz.api import quick_plot_integrated
    from cfizz.api.integrated import GenomeRange

    output = tmp_path / "map"
    quick_plot_integrated(
        hic_file=str(contact_files[0]),
        region=GenomeRange("chr1", 0, 2_000_000),
        resolution=100_000, output=str(output), dpi=60, svg_dpi=60,
    )
    assert output.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
    assert "<svg" in output.with_suffix(".svg").read_text()
