#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example 5_3: Primary Analysis Pileup - 4 类累计分析

只做累计分析，4 类:
1. Saddle plot (A/B compartment 交互)
2. TAD linear pileup (TAD 边界附近信号堆叠, balance+mean+linear)
3. TAD O/E pileup (TAD 边界附近 obs/exp 偏离, OE + mean + log2)
4. APA O/E pileup（以 loop 中心对齐，按像素取中位数，线性色标）

在 cfizz 根目录运行
  python examples/5_3_primary_analysis_pileup.py

运行前先用 5_1 生成特征向量、TAD 边界和 loops。O/E 分析使用各样本独立的期望曲线。
"""

import sys
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import time

import matplotlib
matplotlib.use('Agg')
from cfizz.io.identifiers import read_chromosome
from cfizz.io.paths import cooler_basename, loop as loop_paths, tad as tad_paths


DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")
DATA_DIR = os.path.join(DEMO_DIR, "data")
OUTPUT_ROOT = os.path.join(DEMO_DIR, "output")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "5_1_primary_analysis_template")

FASTA_PATH = os.environ.get("CFIZZ_FASTA", "/path/to/hg38.fa")

SAMPLES = {
    "hiPSC_var": os.path.join(DATA_DIR, "hiPSC_var_chr17.mcool"),
    "hiPSC_nor": os.path.join(DATA_DIR, "hiPSC_nor_chr17.mcool"),
}

PILEUP_DIR = f"{OUTPUT_DIR}/3_pileup"


SADDLE_CHROM = "chr17"
SADDLE_RESOLUTION = 100_000  # 跟 5_1 eigenvector 同 res
SADDLE_N_BINS = 98
SADDLE_VMIN = -1
SADDLE_VMAX = 1
SADDLE_NPROC = 8


TAD_PILEUP_RESOLUTION = 10_000
TAD_PILEUP_WINDOW = 100_000
TAD_PILEUP_FLANK = 300_000
TAD_PILEUP_TOP_N = 1000
TAD_PILEUP_DPI = 300
TAD_PILEUP_NPROC = 8


APA_RESOLUTION = 10_000
APA_WINDOW = 7

APA_OE_FLANK = APA_WINDOW * APA_RESOLUTION
APA_OE_NPROC = 8
APA_OE_DPI = 300
APA_OE_VMIN = 0.5              # obs/exp 中心 1 (linear 直接显示)
APA_OE_VMAX = 2.0
APA_OE_CMAP = 'coolwarm'
APA_OE_COLOR_SCALE = 'linear'
APA_OE_CBAR_LABEL = 'median obs/exp'


def compute_saddle(samples, output_dir, n_bins, vmin, vmax, nproc):
    """
    Saddle plot (A/B compartment 强度矩阵)
    流程:
      1. 读 5_1 已算的全基因组 eigenvector.tsv (必需!)
      2. 调 generate_single_saddle / generate_multi_saddle 算 saddle
    """
    from cfizz.api.integrated.saddle_plot import (
        generate_single_saddle,
        generate_multi_saddle,
    )

    COMP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/compartment"
    from cfizz.io.paths import compartment as compartment_paths

    heatmap_size = 4.0
    eigenvector_paths = {
        sample_name: compartment_paths(
            sample_name, f"{COMP_COMPUTATION_DIR}/{sample_name}",
            SADDLE_CHROM, SADDLE_RESOLUTION,
        )["eig_tsv"]
        for sample_name in samples
    }

    results = []

    for sample_name, mcool_path in samples.items():
        sample_outdir = f"{output_dir}/saddle/{sample_name}"
        os.makedirs(sample_outdir, exist_ok=True)
        start = time.time()
        try:
            eigenvector_path = eigenvector_paths[sample_name]
            if not os.path.isfile(eigenvector_path):
                raise FileNotFoundError(f"5_1 eigenvector 缺失: {eigenvector_path}")

            result = generate_single_saddle(
                cool_file=mcool_path,
                eigenvector_file=eigenvector_path,
                output_dir=sample_outdir,
                sample_name=sample_name,
                cache_dir=f"{sample_outdir}/cache",
                n_bins=n_bins,
                contact_type='cis',
                heatmap_size=heatmap_size,
                vmin=vmin,
                vmax=vmax,
                nproc=nproc,
            )
            if result['status'] != 'success':
                raise ValueError(result.get('error', result['status']))
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_outdir = f"{output_dir}/saddle/multi"
    os.makedirs(multi_outdir, exist_ok=True)
    start = time.time()
    try:
        eigenvector_files = list(eigenvector_paths.values())
        missing = [path for path in eigenvector_files if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"5_1 eigenvector 缺失: {missing}")

        result = generate_multi_saddle(
            cool_files=list(samples.values()),
            eigenvector_files=eigenvector_files,
            output_dir=multi_outdir,
            sample_names=list(samples),
            cache_dir=f"{multi_outdir}/cache",
            n_bins=n_bins,
            contact_type='cis',
            heatmap_size=heatmap_size,
            vmin=vmin,
            vmax=vmax,
            n_cols=len(samples),
            n_rows=1,
            max_workers=2,
            nproc=nproc,
        )
        if result['status'] != 'success':
            raise ValueError(result.get('error', result['status']))
        errors = [f"{row['sample_name']}: {row.get('error', row['status'])}"
                  for row in result['results'] if row['status'] != 'success']
        if errors:
            raise ValueError(", ".join(errors))
        elapsed = time.time() - start
        results.append(("multi", 'success', elapsed))
        print(f"  ✅ multi: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("multi", 'error', elapsed))
        print(f"  ❌ multi: {e}")

    return results


def compute_tad_pileup(samples, output_dir, flank, top_n, dpi):
    """
    TAD 边界附近信号堆叠
    流程:
      1. 读 5_1 已算的 boundaries.tsv (直接读,不是 insulation + 自己提取)
      2. plot_multi_tad_boundary_pileup(...) 画 pileup
    """
    from cfizz.viz.pileup import plot_multi_tad_boundary_pileup
    import pandas as pd

    results = []
    valid_boundaries, valid_mcool, valid_names = [], [], []

    for sample_name, mcool_path in samples.items():
        sample_outdir = f"{output_dir}/tad_pileup/{sample_name}"
        os.makedirs(sample_outdir, exist_ok=True)
        start = time.time()
        try:
            boundaries_path = tad_boundaries_path(sample_name, mcool_path)

            if not os.path.exists(boundaries_path):
                print(f"  ❌ {sample_name}: 5_1 boundaries 缺失: {boundaries_path}")
                results.append((sample_name, 'error', 0))
                continue

            boundaries = pd.read_csv(boundaries_path, sep='\t', converters={'chrom': read_chromosome})
            valid_boundaries.append(boundaries)
            valid_mcool.append(mcool_path)
            valid_names.append(sample_name)

            output_path = f"{sample_outdir}/{sample_name}_tad_pileup"
            plot_multi_tad_boundary_pileup(
                mcool_paths=[mcool_path],
                boundaries_list=[boundaries],
                output_path=output_path,
                sample_names=[sample_name],
                flank=flank,
                resolution=TAD_PILEUP_RESOLUTION,
                dpi=dpi,
                balance=True,
                method='mean',
                color_scale='linear',
                top_n=top_n,
                cbar_label='mean normalized contacts',
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_outdir = f"{output_dir}/tad_pileup/multi"
    os.makedirs(multi_outdir, exist_ok=True)
    start = time.time()
    try:
        if len(valid_boundaries) >= 2:
            output_path = f"{multi_outdir}/tad_pileup_multi"
            plot_multi_tad_boundary_pileup(
                mcool_paths=valid_mcool,
                boundaries_list=valid_boundaries,
                output_path=output_path,
                sample_names=valid_names,
                flank=flank,
                resolution=TAD_PILEUP_RESOLUTION,
                dpi=dpi,
                balance=True,
                method='mean',
                color_scale='linear',
                top_n=top_n,
                cbar_label='mean normalized contacts',
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        else:
            results.append(("multi", 'error', 0))
            print(f"  ❌ multi: 少于 2 sample 有 boundaries")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("multi", 'error', elapsed))
        print(f"  ❌ multi: {e}")

    return results


def tad_boundaries_path(sample_name, mcool_path):
    paths = tad_paths(
        sample_name, f"{OUTPUT_DIR}/1_computation/tad/{sample_name}",
        TAD_PILEUP_RESOLUTION, [TAD_PILEUP_WINDOW], mcool_path=mcool_path,
    )
    return paths['boundaries_tsv'](TAD_PILEUP_WINDOW)


def compute_tad_oe_pileup(samples, output_dir, flank, top_n, dpi, nproc=8):
    """
    TAD boundary pileup (O/E log2 风格)

    与 compute_tad_pileup 的差别:
      - 输入矩阵: balance 矩阵逐元素除以 expected(distance) (O/E)
      - 配色: coolwarm (发散型), vmin/vmax = ±1 (log2 obs/exp 合理范围)
      - 颜色变换: log2(obs/exp)
      - colorbar 标签: 'log2(obs/exp)'

    流程:
      1. 读 5_1 已算的 boundaries.tsv (不重算!)
      2. 算 per-sample P(s) DataFrame (cooltools.expected_cis)
      3. plot_multi_tad_boundary_pileup 带 expected_dfs 画 O/E pileup
    """
    from cfizz.analyze.oe import compute_expected_cis_per_sample
    from cfizz.viz.pileup import plot_multi_tad_boundary_pileup
    import pandas as pd

    results = []

    valid_mcools, valid_bd, valid_names = [], [], []
    for sample_name, mcool_path in samples.items():
        boundaries_path = tad_boundaries_path(sample_name, mcool_path)
        if not os.path.exists(boundaries_path):
            print(f"  ❌ {sample_name}: 5_1 boundaries 缺失: {boundaries_path}")
            results.append((sample_name, 'error', 0))
            continue
        valid_mcools.append(mcool_path)
        valid_bd.append(pd.read_csv(boundaries_path, sep='\t', converters={'chrom': read_chromosome}))
        valid_names.append(sample_name)

    if not valid_mcools:
        return results

    # 单样本图和多样本图复用各样本独立计算的期望曲线。
    print(f"  → per-sample 算 P(s) DataFrame (nproc={nproc})...")
    p_start = time.time()
    samples_dict = dict(zip(valid_names, valid_mcools))
    expected_dfs = compute_expected_cis_per_sample(
        samples_dict, resolution=TAD_PILEUP_RESOLUTION, nproc=nproc, balance=True,
    )
    print(f"  ✓ P(s) 算完 {len(expected_dfs)} 个 sample ({time.time() - p_start:.1f}s)")

    for i, sample_name in enumerate(valid_names):
        sample_outdir = f"{output_dir}/tad_oe_pileup/{sample_name}"
        os.makedirs(sample_outdir, exist_ok=True)
        start = time.time()
        try:
            output_path = f"{sample_outdir}/{sample_name}_tad_oe_pileup"
            plot_multi_tad_boundary_pileup(
                mcool_paths=[valid_mcools[i]],
                boundaries_list=[valid_bd[i]],
                expected_dfs=[expected_dfs[i]],
                output_path=output_path,
                sample_names=[sample_name],
                flank=flank,
                resolution=TAD_PILEUP_RESOLUTION,
                vmin=-1,
                vmax=1,
                cmap='coolwarm',
                color_scale='log2',
                color_scale_for_cbar='log2',
                cbar_label='log2(mean obs/exp)',
                balance=True,
                method='mean',
                top_n=top_n,
                dpi=dpi,
                n_processes=nproc,
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {type(e).__name__}: {e}")

    if len(valid_mcools) >= 2:
        multi_outdir = f"{output_dir}/tad_oe_pileup/multi"
        os.makedirs(multi_outdir, exist_ok=True)
        start = time.time()
        try:
            output_path = f"{multi_outdir}/tad_oe_pileup_multi"
            plot_multi_tad_boundary_pileup(
                mcool_paths=valid_mcools,
                boundaries_list=valid_bd,
                expected_dfs=expected_dfs,
                output_path=output_path,
                sample_names=valid_names,
                flank=flank,
                resolution=TAD_PILEUP_RESOLUTION,
                vmin=-1,
                vmax=1,
                cmap='coolwarm',
                color_scale='log2',
                color_scale_for_cbar='log2',
                cbar_label='log2(mean obs/exp)',
                balance=True,
                method='mean',
                top_n=top_n,
                dpi=dpi,
                n_processes=nproc,
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append(('multi', 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(('multi', 'error', elapsed))
            print(f"  ❌ multi: {type(e).__name__}: {e}")
    else:
        results.append(('multi', 'skipped', 0))
        print(f"  ⏭️ multi: 少于 2 sample 有 boundaries")

    return results


def compute_apa_oe_pileup(samples, output_dir, dpi, nproc=8):
    """
    APA O/E pileup (用户推荐配置: OE + median + linear)

    配置:
      - 输入矩阵: balance 矩阵逐元素除以 expected(distance) (O/E)
      - method: median (抗 outlier, 推荐用于跨 sample 对比)
      - color_scale: linear (直接显示 obs/exp 倍数, 不 log 变换)
      - 配色: coolwarm (发散型)
      - vmin/vmax: 0.5 / 2.0 (obs/exp 中心 1 的合理区间)
      - colorbar 标签: 'median obs/exp' (无 log, 无括号)

    流程:
      1. 读 5_1 已算的 loops.txt (不重算!)
      2. 算 per-sample P(s) DataFrame (cooltools.expected_cis)
      3. compute_apa_oe_pileup_single/multi 画 O/E APA
    """
    from cfizz.analyze.oe import compute_expected_cis_per_sample
    from cfizz.api.integrated.apa_pileup import (
        compute_apa_oe_pileup_single,
        compute_apa_oe_pileup_multi,
    )

    LOOP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/loop"

    results = []

    valid_mcools, valid_loops_paths, valid_names = [], [], []
    for sample_name, mcool_path in samples.items():
        basename = cooler_basename(mcool_path)
        loops_path = loop_paths(basename, f"{LOOP_COMPUTATION_DIR}/{sample_name}", APA_RESOLUTION)["loops_txt"]
        if not os.path.exists(loops_path) or os.path.getsize(loops_path) == 0:
            print(f"  ❌ {sample_name}: 5_1 loops 缺失或空: {loops_path}")
            results.append((sample_name, 'error', 0))
            continue
        valid_mcools.append(mcool_path)
        valid_loops_paths.append(loops_path)
        valid_names.append(sample_name)

    if not valid_mcools:
        return results

    # 每个样本的 P(s) 只计算一次，供单样本图和多样本图复用。
    print(f"  → per-sample 算 P(s) DataFrame (nproc={nproc})...")
    p_start = time.time()
    samples_dict = dict(zip(valid_names, valid_mcools))
    expected_dfs = compute_expected_cis_per_sample(
        samples_dict, resolution=APA_RESOLUTION, nproc=nproc, balance=True,
    )
    print(f"  ✓ P(s) 算完 {len(expected_dfs)} 个 sample ({time.time() - p_start:.1f}s)")

    for i, sample_name in enumerate(valid_names):
        sample_outdir = f"{output_dir}/apa_oe/{sample_name}"
        os.makedirs(sample_outdir, exist_ok=True)
        start = time.time()
        try:
            output_path = f"{sample_outdir}/{sample_name}_apa_oe"
            compute_apa_oe_pileup_single(
                mcool_path=valid_mcools[i],
                loops_path=valid_loops_paths[i],
                expected_df=expected_dfs[i],
                output_path=output_path,
                sample_name=sample_name,
                flank=APA_OE_FLANK,
                resolution=APA_RESOLUTION,
                balance=True,
                method='median',
                vmin=APA_OE_VMIN, vmax=APA_OE_VMAX,
                cmap=APA_OE_CMAP,
                color_scale=APA_OE_COLOR_SCALE,
                cbar_label=APA_OE_CBAR_LABEL,
                dpi=dpi,
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {type(e).__name__}: {e}")

    if len(valid_mcools) >= 2:
        multi_outdir = f"{output_dir}/apa_oe/multi"
        os.makedirs(multi_outdir, exist_ok=True)
        start = time.time()
        try:
            output_path = f"{multi_outdir}/apa_oe_multi"
            compute_apa_oe_pileup_multi(
                mcool_paths=valid_mcools,
                loops_paths=valid_loops_paths,
                expected_dfs=expected_dfs,
                output_path=output_path,
                sample_names=valid_names,
                flank=APA_OE_FLANK,
                resolution=APA_RESOLUTION,
                balance=True,
                method='median',
                vmin=APA_OE_VMIN, vmax=APA_OE_VMAX,
                cmap=APA_OE_CMAP,
                color_scale=APA_OE_COLOR_SCALE,
                cbar_label=APA_OE_CBAR_LABEL,
                dpi=dpi,
                plot_size=4.0,
            )
            elapsed = time.time() - start
            results.append(('multi', 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(('multi', 'error', elapsed))
            print(f"  ❌ multi: {type(e).__name__}: {e}")
    else:
        results.append(('multi', 'skipped', 0))
        print(f"  ⏭️ multi: 少于 2 sample 有 loops")

    return results


def main():
    print("=" * 70)
    print("Example 5_3: Primary Analysis Pileup - 4 类累计分析")
    print("=" * 70)
    print(f"  样本: {list(SAMPLES.keys())}")
    print(f"  输出: {PILEUP_DIR}/")
    print()
    print("4 类累计分析，共 12 张图。")
    print("  1. Saddle plot     (chr17, 100kb, n_bins=98)       3 个: hiPSC_var, hiPSC_nor, multi")
    print("  2. TAD linear      (chr17 全染色体, 10kb, 100kb 窗口) 3 个: hiPSC_var, hiPSC_nor, multi")
    print("  3. TAD O/E pileup  (chr17 全染色体 top1000, log2(obs/exp)) 3 个: hiPSC_var, hiPSC_nor, multi")
    print("  4. APA O/E pileup  (OE + median + linear, 推荐配置) 3 个: hiPSC_var, hiPSC_nor, multi")
    print()
    print("关键决策:")
    print("  - Saddle: 读 5_1 全基因组 eigenvector.tsv")
    print("  - TAD O/E: 读 5_1 已算的 boundaries.tsv + per-sample cooltools.expected_cis (OE + mean + log2)")
    print("  - APA O/E: 读 5_1 已算的 loops.txt + per-sample cooltools.expected_cis + cooltools.pileup (OE + median + linear)")
    print()

    os.makedirs(PILEUP_DIR, exist_ok=True)
    overall_start = time.time()

    summaries = {}
    expected = len(SAMPLES) + 1

    def run_step(step, label, compute, *args, **kwargs):
        print("\n" + "=" * 70)
        print(f"Step {step}: {label}")
        print("=" * 70)
        try:
            results = compute(SAMPLES, PILEUP_DIR, *args, **kwargs)
        except Exception as e:
            print(f"  ❌ {label}: {e}")
            results = []
        successes = sum(status == 'success' for _, status, _ in results)
        summaries[label] = f"{successes}/{expected} 成功"
        return successes == len(results) == expected

    saddle_ok = run_step(
        1, "Saddle", compute_saddle,
        SADDLE_N_BINS, SADDLE_VMIN, SADDLE_VMAX, SADDLE_NPROC,
    )
    tad_ok = run_step(
        2, "TAD linear", compute_tad_pileup,
        TAD_PILEUP_FLANK, TAD_PILEUP_TOP_N, TAD_PILEUP_DPI,
    )
    tad_oe_ok = run_step(
        3, "TAD O/E", compute_tad_oe_pileup,
        TAD_PILEUP_FLANK, TAD_PILEUP_TOP_N, TAD_PILEUP_DPI,
        nproc=TAD_PILEUP_NPROC,
    )
    apa_ok = run_step(
        4, "APA O/E", compute_apa_oe_pileup,
        dpi=APA_OE_DPI,
        nproc=APA_OE_NPROC,
    )
    succeeded = saddle_ok and tad_ok and tad_oe_ok and apa_ok

    total_elapsed = time.time() - overall_start
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    for label, status in summaries.items():
        print(f"  {label + ':':12} {status}")
    print(f"\n  总耗时: {total_elapsed:.1f}s")
    print(f"\n  产物结构:")
    print(f"    {PILEUP_DIR}/")
    print(f"      saddle/{{hiPSC_var, hiPSC_nor, multi}}/")
    print(f"      tad_pileup/{{hiPSC_var, hiPSC_nor, multi}}/")
    print(f"      tad_oe_pileup/{{hiPSC_var, hiPSC_nor, multi}}/")
    print(f"      apa_oe/{{hiPSC_var, hiPSC_nor, multi}}/")

    print("\n" + "=" * 70)
    print("✅ Done!" if succeeded else "❌ 累计分析未完成，请检查以上错误。")
    print("=" * 70)
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
