#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hiPSC_var vs hiPSC_nor 差异 Pileup(Loops APA + TAD boundary pileup)
================================================================

基于 6_1 差异分析结果,做 2 类差异 pileup:
1. Loops APA:差异 loops(hiPSC_var unique / hiPSC_nor unique)在 2 sample mcool 上的 APA
2. TAD boundary pileup:差异 boundaries(hiPSC_var unique / hiPSC_nor unique)在 2 sample mcool 上的 pileup

每类输出 2 张图(gain / lost),每张图 2 子图(hiPSC_var / hiPSC_nor)
预期:hiPSC_var unique loop 在 hiPSC_var 上富集(强中心),在 hiPSC_nor 上弱;反之亦然

样本:hiPSC_var(肿瘤), hiPSC_nor(正常)
限制:chr17
"""

import sys
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import argparse
import json
import logging
from tempfile import NamedTemporaryFile
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import pandas as pd

from cfizz.api.integrated.apa_pileup import compute_apa_oe_pileup_multi
from cfizz.viz.pileup import plot_multi_tad_boundary_pileup
from cfizz.analyze.oe import compute_expected_cis_per_sample
from cfizz.io.identifiers import read_chromosome

DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "demo")
DATA_DIR = os.path.join(DEMO_DIR, "data")
OUTPUT_ROOT = os.path.join(DEMO_DIR, "output")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "5_1_primary_analysis_template")  # 5_1/5_2/6_x 共用

SAMPLES = {
    "hiPSC_var": os.path.join(DATA_DIR, "hiPSC_var_chr17.mcool"),
    "hiPSC_nor": os.path.join(DATA_DIR, "hiPSC_nor_chr17.mcool"),
}

# 6_1 产物(只读)
DIFF_ROOT = Path(OUTPUT_DIR) / "4_differential"
COMPARISON = "hiPSC_var--hiPSC_nor"

APA_RESOLUTION = 10_000
APA_WINDOW = 7
APA_CORNER_SIZE = 5
APA_MIN_DISTANCE = 0  # 设为0,让所有6_1差异loops都参与APA(不过滤近距离loop)

TAD_PILEUP_RESOLUTION = 10_000
TAD_PILEUP_FLANK = 300_000
TAD_PILEUP_TOP_N = 1000
TAD_PILEUP_WINDOWS = [5, 10, 50]  # 50kb/100kb/500kb


def setup_logging(output_root: str):
    log_dir = Path(output_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "6_3_pileup.log"
    logger = logging.getLogger("6_3_pileup")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def read_diff_loops(diff_root, comparison, diff_type, logger) -> pd.DataFrame:
    """
    读差异 loops(gain = hiPSC_var unique, lost = hiPSC_nor unique)
    注: 6_1 实际产物命名规则是 1_1_{sample}_unique_loops.tsv (无 _vs_* 后缀)
    """
    t, c = comparison.split('--')
    loops_dir = Path(diff_root) / 'loops'
    if diff_type == 'gain':
        file = loops_dir / f'1_1_{t}_unique_loops.tsv'
    elif diff_type == 'lost':
        # 6_1 产物命名: 1_1_{c}_unique_loops.tsv (无 _vs_{t} 后缀)
        file = loops_dir / f'1_1_{c}_unique_loops.tsv'
    else:
        raise ValueError(f"diff_type must be 'gain' or 'lost', got {diff_type}")
    df = pd.read_csv(file, sep='\t', header=0,
                     converters={'chrom1': read_chromosome, 'chrom2': read_chromosome})
    df = df[df['chrom1'] == 'chr17']
    logger.info(f"  {diff_type} loops: {len(df)} 个(chr17)")
    return df


def read_diff_tad_boundaries(diff_root, comparison, window_mult, diff_type, logger) -> pd.DataFrame:
    """
    读差异 TAD boundaries(Unique_boundary 类型,区分 hiPSC_var/hiPSC_nor unique)
    """
    t, c = comparison.split('--')
    tad_dir = Path(diff_root) / 'tad_boundary' / f'{window_mult}b'

    if diff_type == 'gain':  # hiPSC_var unique
        # 在 hiPSC_var_vs_hiPSC_nor 文件里,sample1=hiPSC_var 的 Unique_boundary = hiPSC_var 独有
        file = tad_dir / f'{t}_vs_{c}_boundary_classification_final.tsv'
    elif diff_type == 'lost':  # hiPSC_nor unique
        # 在 hiPSC_nor_vs_hiPSC_var 文件里,sample1=hiPSC_nor 的 Unique_boundary = hiPSC_nor 独有
        file = tad_dir / f'{c}_vs_{t}_boundary_classification_final.tsv'
    else:
        raise ValueError(f"diff_type must be 'gain' or 'lost', got {diff_type}")

    df = pd.read_csv(file, sep='\t', converters={'chrom': read_chromosome})
    df = df[df['chrom'] == 'chr17']
    df = df[df['final_classification'] == 'Unique_boundary']
    logger.info(f"  {diff_type} {window_mult}b boundaries: {len(df)} 个(chr17)")
    return df


def _rename_for_pileup(boundaries_df: pd.DataFrame) -> pd.DataFrame:
    """
    6_1 分类结果列名 → pileup 期望的 chrom/start/end
    内部 extract_pileup_snippets 期望这 3 列(viz/pileup.py:163-164)
    """
    return boundaries_df.rename(
        columns={'sample1_start': 'start', 'sample1_end': 'end'}
    )[['chrom', 'start', 'end']].copy()


def plot_file_times(output_prefix):
    files = [Path(f"{output_prefix}.{ext}") for ext in ('png', 'svg')]
    return {file: file.stat().st_mtime_ns for file in files if file.is_file()}


def check_plot(output_prefix, before):
    after = plot_file_times(output_prefix)
    if len(after) != 2 or any(mtime == before.get(file) for file, mtime in after.items()):
        raise RuntimeError(f"未生成预期的 PNG 和 SVG: {output_prefix}")
    return next(iter(after))


def plot_diff_loops_apa(loops_df, diff_type, comparison, output_dir, logger):
    """
    差异 loops APA (OE + median + linear, 用户推荐配置):
    - gain: hiPSC_var unique loops 在 hiPSC_var / hiPSC_nor 上的 APA
    - lost: hiPSC_nor unique loops 在 hiPSC_var / hiPSC_nor 上的 APA
    """
    if len(loops_df) == 0:
        logger.warning(f"  {diff_type} loops 为空,跳过")
        return None

    loop_tsv = Path(output_dir) / f"{diff_type}_loops.tsv"
    # 只写 6 列 BEDPE 格式,不含 header
    bedpe_cols = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
    loops_df[bedpe_cols].to_csv(loop_tsv, sep='\t', index=False, header=False)

    output_prefix = str(Path(output_dir) / f"loops_apa_{diff_type}")

    logger.info(f"  画 {diff_type} APA (OE+median+linear): 2 sample 各自的 mcool + 同一份 {diff_type} loops")

    try:
        before = plot_file_times(output_prefix)
        logger.info(f"  → 算 per-sample P(s) DataFrame (nproc=8)...")
        t_p = time.time()
        sample_names = list(SAMPLES.keys())
        expected_dfs = compute_expected_cis_per_sample(
            SAMPLES, resolution=APA_RESOLUTION, nproc=8, balance=True,
        )
        expected_dfs_dict = dict(zip(sample_names, expected_dfs))
        logger.info(f"  ✓ P(s) 算完 ({time.time() - t_p:.1f}s)")

        compute_apa_oe_pileup_multi(
            mcool_paths=[SAMPLES['hiPSC_var'], SAMPLES['hiPSC_nor']],
            loops_paths=[str(loop_tsv), str(loop_tsv)],
            expected_dfs=[expected_dfs_dict['hiPSC_var'], expected_dfs_dict['hiPSC_nor']],
            output_path=output_prefix,
            sample_names=['hiPSC_var', 'hiPSC_nor'],
            flank=70_000,
            resolution=APA_RESOLUTION,
            balance=True,
            method='median',
            cmap='coolwarm',
            color_scale='linear',
            vmin=0.5, vmax=2.0,            # obs/exp 中心 1 (linear 范围)
            cbar_label='median obs/exp',
            plot_size=4.0,
            dpi=3000,
        )
        return check_plot(output_prefix, before)
    except Exception as e:
        import traceback
        logger.warning(f"  {diff_type} APA 失败: {e}\n{traceback.format_exc()}")
        return None


def plot_diff_tad_pileup(boundaries_df, diff_type, window_mult, comparison, output_dir, logger):
    """
    差异 TAD boundary pileup:
    - gain: hiPSC_var unique boundaries 在 hiPSC_var / hiPSC_nor mcool 上的 pileup
    - lost: hiPSC_nor unique boundaries 在 hiPSC_var / hiPSC_nor mcool 上的 pileup
    """
    if len(boundaries_df) == 0:
        logger.warning(f"  {diff_type} {window_mult}b boundaries 为空,跳过")
        return None

    boundaries_pileup = _rename_for_pileup(boundaries_df)
    # bioframe 需要整数坐标，6_1 导出的坐标可能为浮点数。
    boundaries_pileup = boundaries_pileup.assign(
        start=boundaries_pileup['start'].astype(int),
        end=boundaries_pileup['end'].astype(int),
    )

    output_prefix = str(Path(output_dir) / f"tad_pileup_{diff_type}_{window_mult}b")

    logger.info(f"  画 {diff_type} {window_mult}b TAD pileup: 2 sample + 同一份 diff boundaries (OE+log2 风格)")

    try:
        before = plot_file_times(output_prefix)
        expected_dfs = compute_expected_cis_per_sample(
            {'hiPSC_var': SAMPLES['hiPSC_var'], 'hiPSC_nor': SAMPLES['hiPSC_nor']},
            resolution=TAD_PILEUP_RESOLUTION,
            nproc=8,
        )

        # boundaries_list 是 DataFrame 列表(每 sample 一份)
        plot_multi_tad_boundary_pileup(
            mcool_paths=[SAMPLES['hiPSC_var'], SAMPLES['hiPSC_nor']],
            boundaries_list=[boundaries_pileup, boundaries_pileup],
            output_path=output_prefix,
            sample_names=['hiPSC_var', 'hiPSC_nor'],
            flank=TAD_PILEUP_FLANK,
            resolution=TAD_PILEUP_RESOLUTION,
            vmin=-1,
            vmax=1,
            balance=True,
            method='mean',
            color_scale='log2',
            color_scale_for_cbar='log2',
            cmap='coolwarm',
            plot_size=4.0,
            cbar_label='log2(mean obs/exp)',
            expected_dfs=expected_dfs,
        )
        return check_plot(output_prefix, before)
    except Exception as e:
        import traceback
        logger.warning(f"  {diff_type} {window_mult}b TAD pileup 失败: {e}\n{traceback.format_exc()}")
        return None


def pileup_result(feature_count, output, output_prefix, logger, loop_tsv=None):
    files = [Path(f'{output_prefix}.{ext}') for ext in ('png', 'svg')]
    if loop_tsv is not None:
        files.append(loop_tsv)
    if feature_count == 0:
        logger.info(f"  跳过 {output_prefix.name}: 无差异特征")
        previous_files = [str(file) for file in files if file.is_file()]
        if previous_files:
            logger.warning(f"  保留上次运行的文件（本次跳过）: {', '.join(previous_files)}")
        return {'status': 'skipped_empty', 'feature_count': 0, 'outputs': []}
    if output is None:
        return {'status': 'failed', 'feature_count': feature_count, 'outputs': []}
    return {
        'status': 'written',
        'feature_count': feature_count,
        'outputs': [str(file.resolve()) for file in files],
    }


def run_pileups(args, diff_root, output_root, logger, results):
    logger.info("=" * 60)
    logger.info("1. Loops APA 差异 Pileup")
    logger.info("=" * 60)
    for diff_type in args.diff_types:
        loops_df = read_diff_loops(diff_root, args.comparison, diff_type, logger)
        outdir = output_root / 'loops_apa' / diff_type
        output = None
        if not loops_df.empty:
            outdir.mkdir(parents=True, exist_ok=True)
            output = plot_diff_loops_apa(loops_df, diff_type, args.comparison, outdir, logger)
        results.append({
            'analysis': 'loops_apa',
            'diff_type': diff_type,
            **pileup_result(
                len(loops_df), output, outdir / f'loops_apa_{diff_type}', logger,
                loop_tsv=outdir / f'{diff_type}_loops.tsv',
            ),
        })

    logger.info("=" * 60)
    logger.info("2. TAD boundary 差异 Pileup")
    logger.info("=" * 60)
    for diff_type in args.diff_types:
        for window_mult in args.tad_window_mults:
            boundaries_df = read_diff_tad_boundaries(
                diff_root, args.comparison, window_mult, diff_type, logger
            )
            outdir = output_root / 'tad_pileup' / diff_type / f'{window_mult}b'
            output = None
            if not boundaries_df.empty:
                outdir.mkdir(parents=True, exist_ok=True)
                output = plot_diff_tad_pileup(
                    boundaries_df, diff_type, window_mult, args.comparison, outdir, logger
                )
            results.append({
                'analysis': 'tad_pileup',
                'diff_type': diff_type,
                'window_mult': window_mult,
                **pileup_result(
                    len(boundaries_df), output, outdir / f'tad_pileup_{diff_type}_{window_mult}b', logger,
                ),
            })


def main():
    parser = argparse.ArgumentParser(description="hiPSC_var vs hiPSC_nor 差异 Pileup")
    parser.add_argument('--diff_root', type=Path, help='6_1 比较组输出目录')
    parser.add_argument('--comparison', type=str, default=COMPARISON)
    parser.add_argument('--output_root', type=Path)
    parser.add_argument('--diff_types', choices=['gain', 'lost'], nargs='+', default=['gain', 'lost'])
    parser.add_argument('--tad_window_mults', type=int, nargs='+', default=TAD_PILEUP_WINDOWS)
    args = parser.parse_args()

    diff_root = args.diff_root or DIFF_ROOT / args.comparison
    output_root = args.output_root or diff_root / 'viz'
    output_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output_root)

    print(f"\n{'='*70}")
    print(f"差异 Pileup(Loops APA + TAD boundary pileup)")
    print(f"比较组: {args.comparison}")
    print(f"输入: {diff_root}")
    print(f"输出: {output_root}")
    print(f"{'='*70}")

    results = []
    success = False
    report = output_root / '6_3_pileup_results.json'
    try:
        run_pileups(args, diff_root, output_root, logger, results)
        success = all(result['status'] != 'failed' for result in results)
    finally:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output_root, delete=False) as file:
            json.dump({
                'comparison': args.comparison,
                'input_directory': str(diff_root.resolve()),
                'status': 'complete' if success else 'failed',
                'results': results,
            }, file, ensure_ascii=False, indent=2)
            file.write('\n')
        Path(file.name).replace(report)

    skipped = sum(result['status'] == 'skipped_empty' for result in results)
    print(f"\n{'='*70}")
    print("✅ 差异 Pileup 完成!" if success else "❌ 部分差异 Pileup 失败")
    print(f"跳过空分组: {skipped}/{len(results)}")
    print(f"输出: {output_root}")
    print(f"本次运行报告: {report}")
    print(f"{'='*70}")
    return 0 if success else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except FileNotFoundError as exc:
        sys.exit(f"缺少文件: {exc.filename or exc}")
