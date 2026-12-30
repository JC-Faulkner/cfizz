"""Regression coverage for differential inputs without features in one or both samples."""

from importlib.util import module_from_spec, spec_from_file_location
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from cfizz.analyze.tad import analyze_single_comparison_window, calculate_boundary_context


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples' / 'diff'
COMPARISON = 'hiPSC_var--hiPSC_nor'
BOUNDARY_HEADER = 'chrom\tstart\tend\n'
LOOP_ROW = 'chr17\t100000\t110000\tchr17\t300000\t310000\t.\t77\t.\t.\t2.0\t0.001\t0.002\t2.2\t0.001\t0.002\n'


@pytest.mark.parametrize('control_count', [0, 1])
def test_empty_feature_files_through_differential_compute(tmp_path, monkeypatch, control_count):
    script = tmp_path / 'examples' / 'diff' / '6_1_differential_compute.py'
    script.parent.mkdir(parents=True)
    shutil.copyfile(EXAMPLES / script.name, script)
    primary = tmp_path / 'demo' / 'output' / '5_1_primary_analysis_template'
    for sample, count in [('hiPSC_var', 0), ('hiPSC_nor', control_count)]:
        basename = f'{sample}_chr17'
        comp = primary / '1_computation' / 'compartment' / sample
        comp.mkdir(parents=True)
        (comp / f'eigenvector.{sample}.100k.tsv').write_text(
            'chrom\tstart\tend\tE1\nchr17\t0\t100000\t0.25\n'
        )
        loops = primary / '1_computation' / 'loop' / sample
        loops.mkdir(parents=True)
        (loops / f'{basename}.10k.loops.txt').write_text(LOOP_ROW * count)
        tads = primary / '1_computation' / 'tad' / sample
        tads.mkdir(parents=True)
        for kb in (50, 100, 500):
            (tads / f'2_0.{basename}.10000.{kb}kb.boundaries.tsv').write_text(
                BOUNDARY_HEADER + 'chr17\t1000000\t1010000\n' * count
            )

    result = subprocess.run(
        [sys.executable, str(script), '--run_mode', 'compute'],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr

    diff_root = primary / '4_differential'
    output = diff_root / COMPARISON
    loops = output / 'loops'
    stats = pd.read_csv(loops / 'loops_plot_data.tsv', sep='\t').set_index('sample')
    assert stats['Unique'].to_dict() == stats['total'].to_dict() == {
        'hiPSC_nor': control_count, 'hiPSC_var': 0,
    }
    empty_view = pd.read_csv(loops / 'hiPSC_var_pairing.tsv', sep='\t')
    control_view = pd.read_csv(loops / 'hiPSC_nor_pairing.tsv', sep='\t')
    assert empty_view.empty and empty_view.columns.equals(control_view.columns)
    assert len(control_view) == control_count and control_view['partner_key'].isna().all()
    unique_loops = pd.read_csv(loops / '1_1_hiPSC_nor_unique_loops.tsv', sep='\t')
    assert unique_loops['loop_key'].tolist() == ['chr17_10_30'] * control_count

    for window in (5, 10, 50):
        tads = output / 'tad_boundary' / f'{window}b'
        stats = pd.read_csv(tads / 'tad_plot_data.tsv', sep='\t').set_index('view')
        assert stats['Unique_boundary'].to_dict() == stats['total'].to_dict() == {
            'hiPSC_var': 0, 'hiPSC_nor': control_count,
        }
        for step in ('pairing', 'boundary_classification_final'):
            if step == 'pairing':
                treatment_file = f'hiPSC_var_vs_hiPSC_nor_{window}b_pairing1.tsv'
                control_file = f'hiPSC_var_vs_hiPSC_nor_{window}b_pairing2.tsv'
            else:
                treatment_file = f'hiPSC_var_vs_hiPSC_nor_{step}.tsv'
                control_file = f'hiPSC_nor_vs_hiPSC_var_{step}.tsv'
            empty_view = pd.read_csv(tads / treatment_file, sep='\t')
            control_view = pd.read_csv(tads / control_file, sep='\t')
            assert empty_view.empty and empty_view.columns.equals(control_view.columns)
            assert 'chrom' in empty_view.columns
            assert len(control_view) == control_count
            assert control_view['sample2_start'].isna().all()
            assert control_view['sample1_start'].tolist() == [1000000] * control_count

    spec = spec_from_file_location('differential_viz', EXAMPLES / '6_2_differential_visualization.py')
    viz = module_from_spec(spec)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    spec.loader.exec_module(viz)
    regions = viz.read_tad_diff_regions(diff_root, COMPARISON, 10, logging.getLogger(__name__))
    assert regions['primary_label'].tolist() == ['Unique_boundary'] * control_count
    assert regions['sample2_start'].isna().all()
    assert regions['plot_start'].tolist() == [790000] * control_count
    assert regions['plot_end'].tolist() == [1220000] * control_count


def test_tad_boundaries_on_chromosome_missing_from_partner(tmp_path):
    treatment = tmp_path / 'treatment.tsv'
    treatment.write_text(BOUNDARY_HEADER + 'chr17\t10000\t20000\nchr2\t40000\t50000\n')
    control = tmp_path / 'control.tsv'
    control.write_text(BOUNDARY_HEADER + 'chr17\t10000\t20000\nchr3\t60000\t70000\n')
    analyze_single_comparison_window(
        'treatment--control', 10, str(tmp_path), 'compute', str(treatment), str(control),
    )

    for sample, partner, unmatched in [('treatment', 'control', 'chr2'), ('control', 'treatment', 'chr3')]:
        table = tmp_path / '10b' / f'{sample}_vs_{partner}_boundary_classification_final.tsv'
        result = pd.read_csv(table, sep='\t').set_index('chrom')
        assert result['final_classification'].to_dict() == {
            'chr17': 'Stable_boundary', unmatched: 'Unique_boundary',
        }
        assert result.loc['chr17', 'sample2_start'] == 10000
        assert pd.isna(result.loc[unmatched, 'sample2_start'])


def test_tad_boundary_context_follows_sorted_coordinates():
    boundaries = pd.DataFrame({
        'chrom': ['chr17', 'chr2', 'chr17', 'chr17', 'chr17'],
        'start': [350000, 70000, 0, 480000, 100000],
        'end': [360000, 80000, 10000, 490000, 110000],
    })
    result = calculate_boundary_context(boundaries)
    inf = float('inf')
    assert result['dist_to_upstream'].tolist() == [240000, inf, inf, 120000, 90000]
    assert result['dist_to_downstream'].tolist() == [120000, inf, 90000, inf, 240000]
    assert result['adaptive_threshold'].tolist() == [60000, inf, inf, inf, 45000]


@pytest.mark.parametrize('has_previous_plots', [False, True])
def test_pileup_report_distinguishes_skipped_groups_from_older_plots(tmp_path, has_previous_plots):
    diff_root = tmp_path / COMPARISON
    loops = diff_root / 'loops'
    loops.mkdir(parents=True)
    (loops / '1_1_hiPSC_nor_unique_loops.tsv').write_text('chrom1\tstart1\n')
    tads = diff_root / 'tad_boundary' / '10b'
    tads.mkdir(parents=True)
    (tads / 'hiPSC_nor_vs_hiPSC_var_boundary_classification_final.tsv').write_text(
        'chrom\tsample1_start\tsample1_end\tfinal_classification\n'
    )

    output = diff_root / 'viz'
    previous_files = [
        output / 'loops_apa' / 'lost' / name
        for name in ('loops_apa_lost.png', 'loops_apa_lost.svg', 'lost_loops.tsv')
    ] + [
        output / 'tad_pileup' / 'lost' / '10b' / f'tad_pileup_lost_10b.{ext}'
        for ext in ('png', 'svg')
    ]
    if has_previous_plots:
        for file in previous_files:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(file.name + '\n')
    before = {file: file.stat().st_mtime_ns for file in previous_files if file.exists()}

    result = subprocess.run(
        [sys.executable, str(EXAMPLES / '6_3_differential_pileup.py'),
         '--diff_root', str(diff_root), '--diff_types', 'lost', '--tad_window_mults', '10'],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / '6_3_pileup_results.json').read_text())
    assert report['input_directory'] == str(diff_root)
    assert report['status'] == 'complete'
    assert [(row['analysis'], row['status'], row['outputs']) for row in report['results']] == [
        ('loops_apa', 'skipped_empty', []), ('tad_pileup', 'skipped_empty', []),
    ]
    assert {file: file.stat().st_mtime_ns for file in previous_files if file.exists()} == before
    assert all(file.read_text() == file.name + '\n' for file in before)
    assert all((file.name in result.stderr) == has_previous_plots for file in previous_files)
