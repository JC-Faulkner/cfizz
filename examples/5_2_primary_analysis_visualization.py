#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example 5_2: Primary Analysis Visualization

基于 5_1 的计算结果，可视化 4 个特征：
  1. Heatmap (generate_heatmap / generate_multi_heatmap)
  2. Compartment (plot_compartment / generate_multi_compartment)
  3. TAD (plot_heatmap_with_tad_boundaries / plot_multi_heatmap_with_tad_boundaries)
  4. Loop (plot_heatmap_with_loops / plot_multi_heatmap_with_loops / quick_plot_integrated)

在 cfizz 根目录运行
  python examples/5_2_primary_analysis_visualization.py

可视化区域(chr17 demo mcool):
  - Heatmap/TAD/Loop: chr17:10_000_000 - 12_000_000 (2Mb @ 10kb)
  - Compartment: chr17 示例范围 (0-83M, 100kb)

复用 5_1 的结果，按需计算或读取 O/E 矩阵。
"""

import sys
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import time

import matplotlib
matplotlib.use('Agg')
from cfizz.io.paths import cooler_basename


DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")
DATA_DIR = os.path.join(DEMO_DIR, "data")
OUTPUT_ROOT = os.path.join(DEMO_DIR, "output")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "5_1_primary_analysis_template")

FASTA_PATH = os.environ.get("CFIZZ_FASTA", "/path/to/hg38.fa")

SAMPLES = {
    "hiPSC_var": os.path.join(DATA_DIR, "hiPSC_var_chr17.mcool"),
    "hiPSC_nor": os.path.join(DATA_DIR, "hiPSC_nor_chr17.mcool"),
}

COMP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/compartment"
TAD_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/tad"
LOOP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/loop"

VIZ_DIR = f"{OUTPUT_DIR}/2_visualization"


def viz_already_done(viz_dir: str, min_files: int = 1) -> bool:
    """
    检查 viz_dir 是否有 PNG/SVG 产物
    至少 min_files 个文件就认为已完成
    """
    if not os.path.isdir(viz_dir):
        return False
    files = [f for f in os.listdir(viz_dir)
             if f.endswith('.png') or f.endswith('.svg')]
    return len(files) >= min_files


def visualize_heatmap(samples, viz_dir):
    """
    可视化基础热图(单 sample + 多 sample + quick_plot_integrated)
    范围:chr17:43.5M-43.7M, res=10kb
    """
    from cfizz.viz.heatmap import generate_heatmap, generate_multi_heatmap
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = 10_000

    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/heatmap/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)
        start = time.time()
        try:
            generate_heatmap(
                file_path=mcool_path,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                output_dir=sample_viz_dir,
                balance=False,
                cmap='Reds',
                formats=('png', 'svg'),
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/heatmap/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    start = time.time()
    try:
        generate_multi_heatmap(
            file_paths=list(samples.values()),
            sample_names=list(samples.keys()),
            chrom=chrom,
            resolution=resolution,
            start_pos=start_pos,
            end_pos=end_pos,
            output_dir=multi_viz_dir,
            balance=False,
            cmap='Reds',
            plot_size=4, 
            formats=('png', 'svg'),
        )
        elapsed = time.time() - start
        results.append(("multi", 'success', elapsed))
        print(f"  ✅ multi: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("multi", 'error', elapsed))
        print(f"  ❌ multi: {e}")

    qp_viz_dir = f"{viz_dir}/heatmap/quick_plot_integrated"
    os.makedirs(qp_viz_dir, exist_ok=True)
    start = time.time()
    try:
        hics = []
        for i, (sample_name, mcool_path) in enumerate(samples.items()):
            flip = (i == 1)  # 第二个 sample 翻转对齐
            hics.append({
                'file': mcool_path,
                'name': sample_name,
                'cmap': 'Reds',
                'color_scale': 'linear',
                'balance': False,
                'resolution': resolution,
                'flip_vertical': flip,
                'triangle_ratio': 1,
            })
        output = f"{qp_viz_dir}/heatmap_quick_plot"
        quick_plot_integrated(
            hics=hics,
            region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
            output=output,
            n_tracks=0,
            dpi=300,
            width_cm=6.0,
        )
        elapsed = time.time() - start
        results.append(("quick_plot_integrated", 'success', elapsed))
        print(f"  ✅ quick_plot_integrated: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("quick_plot_integrated", 'error', elapsed))
        print(f"  ❌ quick_plot_integrated: {e}")

    return results


def visualize_compartment(samples, viz_dir, comp_dir):

    """
    可视化 Compartment(单 sample + 多 sample)
    范围:chr17 示例范围(0 - 83M), res=100kb
    流程:
      1. load_or_compute_oe_matrix() 算 O/E 矩阵(缓存 npy)
      2. plot_compartment 单 sample 画图(读路径)
      3. generate_multi_compartment 多 sample 画图(读路径列表)
    """
    from cfizz.viz.compartment import (
        plot_compartment,
        generate_multi_compartment,
    )
    from cfizz.analyze.oe import load_or_compute_oe_matrix

    results = []
    chrom = "chr17"
    start_pos = 0
    end_pos = 83_000_000  # 固定展示 0–83 Mb，设为 None 可覆盖末尾不足一个 bin 的区段
    resolution = 100_000

    multi_eig_paths = []
    multi_oe_paths = []
    multi_sample_names = []

    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/compartment/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        from cfizz.io.paths import compartment as compartment_paths
        eig_path = compartment_paths(
            sample_name, os.path.join(comp_dir, sample_name), chrom, resolution
        )["eig_tsv"]
        if not os.path.exists(eig_path):
            print(f"  ❌ {sample_name}: 5_1 eigenvector 缺失: {eig_path}")
            results.append((sample_name, 'error', 0))
            continue

        # 缓存到 sample_viz_dir(避免污染 5_1 的 1_computation 目录)
        start = time.time()
        try:
            oe_matrix, oe_metadata = load_or_compute_oe_matrix(
                mcool_path=mcool_path,
                chrom=chrom,
                resolution=resolution,
                output_dir=sample_viz_dir,
                sample_name=sample_name,
                balance=False,
                force_recompute=False,  # 校验数据来源、分辨率与 balance 后复用缓存
            )
            print(f"  [{sample_name}] O/E 矩阵 shape: {oe_matrix.shape}, "
                  f"elapsed: {time.time()-start:.1f}s")

            oe_npy_path = compartment_paths(
                sample_name, sample_viz_dir, chrom, resolution
            )["oe_npy"]

            plot_result = plot_compartment(
                eig_tsv_path=eig_path,
                oe_npy_path=oe_npy_path,
                output_dir=sample_viz_dir,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                sample_name=sample_name,
            )
            if plot_result["status"] != "success":
                raise ValueError(plot_result["error"])
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")

            multi_eig_paths.append(eig_path)
            multi_oe_paths.append(oe_npy_path)
            multi_sample_names.append(sample_name)
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    if len(multi_eig_paths) >= 2:
        multi_viz_dir = f"{viz_dir}/compartment/multi"
        os.makedirs(multi_viz_dir, exist_ok=True)
        start = time.time()
        try:
            multi_result = generate_multi_compartment(
                eig_tsv_paths=multi_eig_paths,
                oe_npy_paths=multi_oe_paths,
                output_dir=multi_viz_dir,
                sample_names=multi_sample_names,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                plot_size=4
            )
            if multi_result["status"] != "success":
                raise ValueError([r.get("error") for r in multi_result["results"] if "error" in r])
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    return results


def visualize_tad(samples, viz_dir, tad_dir):
    """
    可视化 TAD(单 sample + 多 sample)
    范围:chr17:43.5M-44.5M (1Mb, 可看到 5-10 个 TAD), res=10kb, window=100kb

    使用 quick_plot_integrated + insulation_path (参考 3_2_tad_visualization.py)
    """
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = 10_000
    window_size = 100_000

    valid_pairs = []
    for sample_name, mcool_path in samples.items():
        insulation_path = f"{tad_dir}/{sample_name}/1_0.{cooler_basename(mcool_path)}.{resolution}.insulation.tsv"
        if os.path.exists(insulation_path):
            valid_pairs.append((sample_name, mcool_path, insulation_path))

    for sample_name, mcool_path, insulation_path in valid_pairs:
        sample_viz_dir = f"{viz_dir}/tad/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        start = time.time()
        try:
            output = f"{sample_viz_dir}/{sample_name}_tad"
            quick_plot_integrated(
                hics=[{
                    'file': mcool_path,
                    'triangle_ratio': 1,
                    'cmap': 'Reds',
                    'balance': False,
                    'name': sample_name,
                    'insulation_path': insulation_path,
                    'window_size': window_size,
                    'boundary_cmap': 'Blues',
                    'boundary_alpha': 0.9
                }],
                tracks=[],
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                width_cm=6,
                gap_cm=0.2,
                left_margin_cm=1.0,
                right_margin_cm=2.0,
                dpi=300
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/tad/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    
    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            # hiPSC_var 不翻转, hiPSC_nor 翻转用于对齐比较, 配色统一用 Reds
            hics = []
            for i, (sample_name, mcool_path, insulation_path) in enumerate(valid_pairs):
                flip = (i == 1)
                hics.append({
                    'file': mcool_path,
                    'triangle_ratio': 0.5,
                    'cmap': 'Reds',
                    'balance': False,
                    'name': sample_name,
                    'flip_vertical': flip,
                    'insulation_path': insulation_path,  # 各自用自己的 boundary
                    'window_size': window_size,
                    'boundary_cmap': 'Blues',
                    'boundary_alpha': 0.9
                })
            
            output = f"{multi_viz_dir}/tad_multi"
            quick_plot_integrated(
                hics=hics,
                tracks=[],
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                width_cm=6,
                gap_cm=0.2,
                left_margin_cm=1.0,
                right_margin_cm=2.0,
                dpi=300
            )
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    return results


def visualize_loop(samples, viz_dir, loop_dir):
    """
    可视化 Loop(单 sample + 多 sample + quick_plot_integrated)
    范围:chr17:43.5M-43.7M (200kb, 与 heatmap 同区域), res=10kb
    """
    from cfizz.viz.loop import (
        plot_heatmap_with_loops,
        plot_multi_heatmap_with_loops,
    )
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = 10_000

    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/loop/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        loops_path = f"{loop_dir}/{sample_name}/{cooler_basename(mcool_path)}.10k.loops.txt"

        if not os.path.exists(loops_path):
            print(f"  ❌ {sample_name}: loops.txt 缺失: {loops_path}")
            results.append((sample_name, 'error', 0))
            continue

        start = time.time()
        try:
            output_path = f"{sample_viz_dir}/{sample_name}_loops"
            plot_heatmap_with_loops(
                mcool_path=mcool_path,
                loops_path=loops_path,
                output_path=output_path,
                chrom=chrom,
                start=start_pos,
                end=end_pos,
                resolution=resolution,
                loop_color='blue',
                loop_alpha=0.6,
                loop_size=8,
                balance=False,
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/loop/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    valid_pairs = []
    for sample_name, mcool_path in samples.items():
        loops_path = f"{loop_dir}/{sample_name}/{cooler_basename(mcool_path)}.10k.loops.txt"
        if os.path.exists(loops_path) and os.path.getsize(loops_path) > 0:
            valid_pairs.append((sample_name, mcool_path, loops_path))

    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            output_path = f"{multi_viz_dir}/loops_multi"
            plot_multi_heatmap_with_loops(
                mcool_paths=[p[1] for p in valid_pairs],
                loops_paths=[p[2] for p in valid_pairs],
                output_path=output_path,
                sample_names=[p[0] for p in valid_pairs],
                chrom=chrom,
                start=start_pos,
                end=end_pos,
                resolution=resolution,
                loop_color='blue',
                loop_alpha=0.6,
                loop_size=8,
                balance=False,
                plot_size=4,
            )
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    # hiPSC_var 不翻转, hiPSC_nor 翻转用于对齐比较
    qp_viz_dir = f"{viz_dir}/loop/quick_plot_integrated"
    os.makedirs(qp_viz_dir, exist_ok=True)
    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            hics = []
            for i, (sample_name, mcool_path, loops_path) in enumerate(valid_pairs):
                flip = (i == 1)
                hics.append({
                    'file': mcool_path,
                    'name': sample_name,
                    'cmap': 'Reds',
                    'color_scale': 'linear',
                    'balance': False,
                    'resolution': resolution,
                    'flip_vertical': flip,
                    'loops_path': loops_path,
                    'loop_color': 'blue',
                    'loop_alpha': 0.8,
                    'loop_size': 8,
                })
            output = f"{qp_viz_dir}/quick_plot_integrated"
            quick_plot_integrated(
                hics=hics,
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                n_tracks=0,
                dpi=3000,
                width_cm=6.0,
            )
            elapsed = time.time() - start
            results.append(("quick_plot_integrated", 'success', elapsed))
            print(f"  ✅ quick_plot_integrated: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("quick_plot_integrated", 'error', elapsed))
            print(f"  ❌ quick_plot_integrated: {e}")

    return results


def main():
    print("=" * 70)
    print("Example 5_2: Primary Analysis Visualization")
    print("=" * 70)
    print(f"  样本: {list(SAMPLES.keys())}")
    print(f"  输入: {OUTPUT_DIR}/1_computation/  (5_1 产物)")
    print(f"  输出: {VIZ_DIR}/")
    print()
    print("4 个块,13 个可视化(已有产物会跳过):")
    print("  1. Heatmap         (chr17:10-12M, 10kb)  3 个: hiPSC_var, hiPSC_nor, multi")
    print("  2. Compartment     (chr17 示例范围, 100kb)     3 个: hiPSC_var, hiPSC_nor, multi")
    print("  3. TAD             (chr17:43.5-44.5M, 10kb)  3 个: hiPSC_var, hiPSC_nor, multi")
    print("  4. Loop            (chr17:10-12M, 10kb)  4 个: hiPSC_var, hiPSC_nor, multi, quick_plot_integrated")
    print()

    os.makedirs(VIZ_DIR, exist_ok=True)
    overall_start = time.time()

    print("=" * 70)
    print("Step 1: Heatmap 可视化")
    print("=" * 70)
    if (viz_already_done(f"{VIZ_DIR}/heatmap/hiPSC_var") 
        and viz_already_done(f"{VIZ_DIR}/heatmap/hiPSC_nor")
        and viz_already_done(f"{VIZ_DIR}/heatmap/multi")
        and viz_already_done(f"{VIZ_DIR}/heatmap/quick_plot_integrated")):
        print("  ⏭️  heatmap 全部已有产物,跳过整块")
        heatmap_results = []
    else:
        heatmap_results = visualize_heatmap(SAMPLES, VIZ_DIR)

    print("\n" + "=" * 70)
    print("Step 2: Compartment 可视化")
    print("=" * 70)
    if viz_already_done(f"{VIZ_DIR}/compartment/multi"):
        print("  ⏭️  compartment/multi 已有产物,跳过整块")
        comp_results = []
    elif viz_already_done(f"{VIZ_DIR}/compartment/hiPSC_var") and viz_already_done(f"{VIZ_DIR}/compartment/hiPSC_nor"):
        print("  ⏭️  compartment/hiPSC_var + hiPSC_nor 已有产物,跳过单 sample")
        comp_results = []
    else:
        comp_results = visualize_compartment(SAMPLES, VIZ_DIR, COMP_COMPUTATION_DIR)

    print("\n" + "=" * 70)
    print("Step 3: TAD 可视化")
    print("=" * 70)
    if viz_already_done(f"{VIZ_DIR}/tad/multi") and viz_already_done(f"{VIZ_DIR}/tad/hiPSC_var") and viz_already_done(f"{VIZ_DIR}/tad/hiPSC_nor"):
        print("  ⏭️  tad 全部已有产物,跳过整块")
        tad_results = []
    else:
        tad_results = visualize_tad(SAMPLES, VIZ_DIR, TAD_COMPUTATION_DIR)

    print("\n" + "=" * 70)
    print("Step 4: Loop 可视化")
    print("=" * 70)
    if (viz_already_done(f"{VIZ_DIR}/loop/quick_plot_integrated")
        and viz_already_done(f"{VIZ_DIR}/loop/multi")
        and viz_already_done(f"{VIZ_DIR}/loop/hiPSC_var")
        and viz_already_done(f"{VIZ_DIR}/loop/hiPSC_nor")):
        print("  ⏭️  loop 全部已有产物,跳过整块")
        loop_results = []
    else:
        loop_results = visualize_loop(SAMPLES, VIZ_DIR, LOOP_COMPUTATION_DIR)

    total_elapsed = time.time() - overall_start
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    def count_success(results):
        return sum(1 for r in results if r[1] == 'success')

    def count_skipped(block_name, results):
        if block_name == "Heatmap":
            return "skipped" if not results else f"{count_success(results)}/{len(results)}"
        elif block_name == "Compartment":
            return "skipped" if not results else f"{count_success(results)}/{len(results)}"
        elif block_name == "TAD":
            return "skipped" if not results else f"{count_success(results)}/{len(results)}"
        elif block_name == "Loop":
            return "skipped" if not results else f"{count_success(results)}/{len(results)}"

    print(f"  Heatmap:     {count_skipped('Heatmap', heatmap_results)}")
    print(f"  Compartment: {count_skipped('Compartment', comp_results)}")
    print(f"  TAD:         {count_skipped('TAD', tad_results)}")
    print(f"  Loop:        {count_skipped('Loop', loop_results)}")
    print(f"\n  总耗时: {total_elapsed:.1f}s")
    print("\n  产物结构:")
    print(f"    {VIZ_DIR}/")
    print("      heatmap/{hiPSC_var, hiPSC_nor, multi}/")
    print("      compartment/{hiPSC_var, hiPSC_nor, multi}/")
    print("      tad/{hiPSC_var, hiPSC_nor, multi}/")
    print("      loop/{hiPSC_var, hiPSC_nor, multi, quick_plot_integrated}/")

    print("\n" + "=" * 70)
    print("✅ Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
