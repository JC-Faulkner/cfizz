"""Regression coverage for chromosome labels in genomic tables and comparisons."""

import logging
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from cfizz.analyze._compartment_cache import load_exports, save_exports
from cfizz.analyze._compartment_quality import cached_gc_track
from cfizz.analyze.compartment import (
    calculate_compartment_diff,
    load_compartment_data,
    load_plot_data,
)
from cfizz.analyze.loop import call_loops_hiccups, find_matching_loops, load_loops_data
from cfizz.analyze.tad import analyze_single_comparison_window, create_tad_annotation_fast
from cfizz.io.insulation import read_insulation_from_file, read_insulation_scores
from cfizz.io.loops import LoopSet, read_loops, read_loops_bedpe
from cfizz.io.tad import merge_tads, read_tads_bed


LABELS = ['1', '01', 'NA', 'NULL']
LOGGER = logging.getLogger(__name__)


@pytest.mark.parametrize('with_score', [False, True])
def test_tad_bed_preserves_chromosomes_and_optional_scores(tmp_path, with_score):
    path = tmp_path / 'tads.bed'
    rows = [f'{label}\t0\t10000' for label in [*LABELS, '']]
    scores = ['2.5', '3.5', 'NA', '4', '5']
    if with_score:
        rows = [f'{row}\t{score}' for row, score in zip(rows, scores)]
    path.write_text('\n'.join(rows) + '\n')

    tads = read_tads_bed(path)
    assert tads['chrom'].iloc[:-1].tolist() == LABELS
    assert pd.isna(tads['chrom'].iloc[-1])
    assert tads['start'].tolist() == [0] * 5
    if with_score:
        assert tads['score'].dropna().tolist() == [2.5, 3.5, 4, 5]
        assert pd.isna(tads['score'].iloc[2])
    else:
        assert tads['score'].tolist() == [1.0] * 5


@pytest.mark.parametrize('with_score', [False, True])
def test_loop_bedpe_preserves_both_anchors_and_optional_scores(tmp_path, with_score):
    path = tmp_path / 'loops.bedpe'
    rows = [f'{label}\t0\t10000\t{label}\t40000\t50000' for label in [*LABELS, '']]
    if with_score:
        rows[0] += '\t4.25'
        rows[1:] = [f'{row}\tNA' for row in rows[1:]]
    path.write_text('\n'.join(rows) + '\n')

    loops = read_loops_bedpe(path)
    for table in (loops, read_loops(path)):
        for column in ('chrom1', 'chrom2'):
            assert table[column].iloc[:-1].tolist() == LABELS
            assert pd.isna(table[column].iloc[-1])
    assert read_loops(path, chrom='NA', start=0, end=50000)['chrom1'].tolist() == ['NA']
    if with_score:
        assert loops['score'].iloc[0] == 4.25
        assert loops['score'].iloc[1:].isna().all()
    else:
        assert loops['score'].tolist() == [1.0] * 5


def test_merges_require_the_same_chromosomes(tmp_path):
    tad_path = tmp_path / 'tads.bed'
    tad_path.write_text('1\t0\t10000\n01\t0\t10000\n1\t10000\t20000\n')
    tads = merge_tads(read_tads_bed(tad_path)).set_index('chrom')
    assert tads['end'].to_dict() == {'1': 20000, '01': 10000}

    loop_path = tmp_path / 'loops.bedpe'
    loop_path.write_text(
        '1\t0\t10000\t1\t40000\t50000\n'
        '1\t10000\t20000\t01\t50000\t60000\n'
        '1\t20000\t30000\t1\t60000\t70000\n'
        '01\t0\t10000\t1\t40000\t50000\n'
    )
    loops = LoopSet.from_bedpe(loop_path).merge_loops().loops
    assert loops.set_index(['chrom1', 'chrom2'])['start1'].to_dict() == {
        ('1', '1'): 10000, ('1', '01'): 10000, ('01', '1'): 0,
    }


def test_insulation_preserves_labels_and_numeric_missing_values(tmp_path):
    path = tmp_path / 'insulation.tsv'
    header = 'chrom\tstart\tend\tlog2_insulation_score_50000\tis_boundary_50000\n'
    rows = [f'{label}\t0\t10000\t{score}\tFalse\n'
            for label, score in zip(LABELS, ['1.25', '-1.5', '2.25', 'NA'])]
    path.write_text(header + ''.join(rows))

    assert read_insulation_from_file(path)['chrom'].tolist() == LABELS
    for label, value in [('1', 1.25), ('01', -1.5), ('NA', 2.25)]:
        assert read_insulation_scores(path, 50000, chrom=label)['insulation_score'].tolist() == [value]
    scores = read_insulation_scores(path, 50000, chrom='NULL')['insulation_score']
    assert len(scores) == 1 and scores.isna().all()

    path.write_text(header + ''.join(rows) + '\t0\t10000\t4\tFalse\n')
    assert pd.isna(read_insulation_from_file(path)['chrom'].iloc[-1])
    with pytest.raises(ValueError, match='invalid genomic bins'):
        read_insulation_scores(path, 50000)


def test_tad_annotation_matches_lexical_chromosome_sizes(tmp_path):
    tad_path = tmp_path / 'tads.tsv'
    tad_path.write_text('chrom\tstart\tend\n1\t0\t10000\n01\t0\t20000\n\t0\t10000\n')
    sizes_path = tmp_path / 'chrom.sizes'
    sizes_path.write_text('1\t10000\n01\t20000\n')
    output = tmp_path / 'annotation.tsv'
    create_tad_annotation_fast(tad_path, sizes_path, output, bin_size=10000)

    annotated = pd.read_csv(output, sep='\t', dtype={'chrom': str})
    assert annotated['chrom'].value_counts().to_dict() == {'1': 1, '01': 2}


@pytest.mark.parametrize('chrom_column', ['chrom', 'Chromosome'])
def test_compartment_differences_join_exact_labels_and_reload_them(tmp_path, chrom_column):
    control_path = tmp_path / 'control.tsv'
    case_path = tmp_path / 'case.tsv'
    header = f'{chrom_column}\tstart\tend\tE1\n'
    control_path.write_text(header + '1\t0\t10000\t0.25\n01\t0\t10000\t-0.75\n\t0\t10000\t1\n')
    case_path.write_text(header + '1\t0\t10000\t0.5\n01\t0\t10000\t-0.875\n\t0\t10000\t1\n')
    control = load_compartment_data(control_path, LOGGER)
    case = load_compartment_data(case_path, LOGGER)
    assert control['chrom'].iloc[:2].tolist() == ['1', '01']
    assert pd.isna(control['chrom'].iloc[2])

    result = calculate_compartment_diff(control, case, 'case', LOGGER).set_index('chrom')
    assert result['compartment_change_case'].to_dict() == {'1': 'Stable_A', '01': 'Stable_B'}
    assert result['dE1_case_vs_control'].to_dict() == {'1': 0.25, '01': -0.125}
    plot_path = tmp_path / 'compartment_plot_data.tsv'
    result.to_csv(plot_path, sep='\t')
    assert set(load_plot_data(plot_path, LOGGER)['chrom']) == {'1', '01'}


def test_compartment_differences_reject_duplicate_keys():
    bins = pd.DataFrame({'chrom': ['01', '01'], 'start': [0, 0], 'end': [10000, 10000], 'E1': [1, -1]})
    with pytest.raises(pd.errors.MergeError, match='not unique'):
        calculate_compartment_diff(bins, bins, 'case', LOGGER)


def test_gc_cache_accepts_literal_missing_value_tokens_as_chromosomes(tmp_path):
    fasta = tmp_path / 'reference.fa'
    fasta.write_text('>NA\nACGT\n')
    output = tmp_path / 'gc.tsv'
    bins = pd.DataFrame({'chrom': LABELS, 'start': [0] * 4, 'end': [4] * 4})
    track = bins.assign(gc=[0.12345678912345678, 0.25, 0.5, np.nan])
    calculate = Mock(return_value=track)
    cached_gc_track(bins, fasta, output, calculate)
    cached = cached_gc_track(bins, fasta, output, calculate)

    calculate.assert_called_once()
    pd.testing.assert_frame_equal(cached, track)


def test_eigenvector_cache_preserves_labels_and_missing_components(tmp_path):
    bins = pd.DataFrame({'chrom': pd.Categorical(LABELS), 'start': [0] * 4, 'end': [4] * 4})
    vectors = bins.assign(
        E1=[0.12345678912345678, 0.25, 0.5, np.nan], compartment=['A-like'] * 4,
        phasing_status=['phased'] * 4, assignment_reason=[''] * 4,
    )
    parameters = {'n_eigs': 1}
    save_exports(
        tmp_path, '4', parameters, eigenvector=vectors,
        eigenvalues=bins, compartment_labels=bins, compartment_qc=bins,
    )

    cached = load_exports(tmp_path, '4', parameters, bins)
    pd.testing.assert_frame_equal(cached, vectors, check_dtype=False)
    pd.testing.assert_series_equal(cached['chrom'], bins['chrom'])


def test_differential_loop_matching_requires_both_anchors(tmp_path):
    suffix = '\t.\t4\t.\t.\t2.5\t0.001\t0.01\t3.5\t0.001\t0.01\n'
    first = tmp_path / 'first.bedpe'
    second = tmp_path / 'second.bedpe'
    first.write_text('1\t0\t10000\t1\t40000\t50000' + suffix +
                     '1\t0\t10000\tNA\t40000\t50000' + suffix +
                     'NA\t0\t10000\tNULL\t40000\t50000' + suffix)
    second.write_text('01\t0\t10000\t01\t40000\t50000' + suffix +
                      '1\t0\t10000\tNULL\t40000\t50000' + suffix +
                      'NA\t0\t10000\tNULL\t40000\t50000' + suffix)

    match = find_matching_loops(load_loops_data(first), load_loops_data(second), 'first', 'second')
    assert match['common_loops'] == 1
    assert match['loops1_df']['is_stable'].tolist() == [False, False, True]
    assert match['loops2_df']['is_stable'].tolist() == [False, False, True]


def test_loop_cache_preserves_chromosomes(tmp_path):
    path = tmp_path / 'loops.csv'
    path.write_text('chrom1,start1,end1,chrom2,start2,end2,score\n01,0,10000,1,40000,50000,NA\n')
    loops = call_loops_hiccups(np.zeros((0, 0)), 10000, cache_path=path)

    assert loops[['chrom1', 'chrom2']].values.tolist() == [['01', '1']]
    assert loops['score'].isna().all()


def test_boundary_pairing_keeps_padded_chromosomes_distinct(tmp_path):
    treatment = tmp_path / 'treatment.tsv'
    treatment.write_text('chrom\tstart\tend\n1\t10000\t20000\nNA\t20000\t30000\n')
    control = tmp_path / 'control.tsv'
    control.write_text('chrom\tstart\tend\n01\t10000\t20000\nNA\t20000\t30000\n')
    analyze_single_comparison_window('A--B', 5, tmp_path, 'compute', treatment, control)

    for first, second, unmatched in [('A', 'B', '1'), ('B', 'A', '01')]:
        path = tmp_path / '5b' / f'{first}_vs_{second}_boundary_classification_final.tsv'
        results = pd.read_csv(path, sep='\t', dtype={'chrom': str}, keep_default_na=False)
        assert results.set_index('chrom')['final_classification'].to_dict() == {
            unmatched: 'Unique_boundary', 'NA': 'Stable_boundary',
        }
