#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
差异分析(Compartment + TAD + Loops)
===================================

基于 5_1 主分析产物,做三类差异分析:
1. Compartment 差异(Stable_A/B/A_to_B/B_to_A)
2. TAD 边界差异(Unique/Boundary_shift/Stable),3 个窗口倍数
3. Loops 差异(gain/lost/common,HiCCUPS q-value 乘积)

每个类别输出:
- 主分析结果(diff_*.tsv)
- 统计图

样本:hiPSC_var(肿瘤),hiPSC_nor(正常)
"""

import sys
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np

from cfizz.io.paths import resolution_label
from cfizz.analyze.compartment import (
    load_compartment_data,
    calculate_compartment_diff,
    save_plot_data as save_compartment_plot_data,
    load_plot_data as load_compartment_plot_data,
    plot_compartment_scatter,
    analyze_single_comparison as analyze_compartment,
    merge_diff_regions,
    COLORS_DICT,
)
from cfizz.analyze.tad import (
    calculate_boundary_context,
    generate_dual_direction_pairing,
    generate_final_classification,
    save_plot_data_tad,
    load_plot_data_tad,
    plot_tad_stacked_bar,
    analyze_single_comparison_window,
    TAD_COLORS,
    WINDOW_MULTIPLES,
    get_actual_window,
)
from cfizz.analyze.loop import (
    load_loops_data,
    find_matching_loops,
    calculate_sample_stats,
    save_plot_data_loops,
    load_plot_data_loops,
    plot_loops_stacked_bar,
    analyze_single_comparison_loops,
    LOOP_COLORS,
)

DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "demo")
DATA_DIR = os.path.join(DEMO_DIR, "data")

SAMPLES = {
    "hiPSC_var": os.path.join(DATA_DIR, "hiPSC_var_chr17.mcool"),
    "hiPSC_nor": os.path.join(DATA_DIR, "hiPSC_nor_chr17.mcool"),
}

# 可选: 显示名称映射。默认 None = 走最原汁原味(sample ID)
SAMPLE_DISPLAY_NAMES = None


def get_display_name(sample: str) -> str:
    """获取样本的显示名称 — 默认用 sample ID,可选映射

    参数:
        sample: 样本 ID(如 "hiPSC_var")

    返回:
        显示名称 — 默认 = sample ID,配 SAMPLE_DISPLAY_NAMES 后 = 映射值
    """
    if SAMPLE_DISPLAY_NAMES is None:
        return sample
    return SAMPLE_DISPLAY_NAMES.get(sample, sample)

COMPARISONS = [("hiPSC_var", "hiPSC_nor")]  # (treatment, control) = (肿瘤, 正常)

BASE_5_1 = Path(DEMO_DIR) / "output" / "5_1_primary_analysis_template" / "1_computation"

# TAD 窗口配置 - WINDOW_MULTIPLES 映射到实际文件名
# window_mult: (实际kb数, 文件中的kb字符串)
TAD_WINDOW_CONFIG = {
    50: ("500kb", "500kb"),
    10: ("100kb", "100kb"),
    5: ("50kb", "50kb"),
}

def get_compartment_path(sample: str, resolution: int = 100_000) -> Path:
    """获取 Compartment E1 文件路径"""
    res_str = resolution_label(resolution)
    return (
        BASE_5_1 / "compartment" / sample
        / f"eigenvector.{sample}.{res_str}.tsv"
    )


# demo mcool 文件名是 hiPSC_var_chr17.mcool / hiPSC_nor_chr17.mcool
# process_tads 内部从 mcool 文件名推导 basename,5_1 实际产物用 {sample}_chr17 后缀
SAMPLE_BASENAMES = {
    "hiPSC_var": "hiPSC_var_chr17",
    "hiPSC_nor": "hiPSC_nor_chr17",
}


def get_tad_boundaries_path(sample: str, window_mult: int) -> Path:
    """获取 TAD boundaries 文件路径"""
    basename = SAMPLE_BASENAMES.get(sample, f"{sample}_1000")
    _, window_str = TAD_WINDOW_CONFIG[window_mult]
    return BASE_5_1 / "tad" / sample / f"2_0.{basename}.10000.{window_str}.boundaries.tsv"


def get_loop_path(sample: str) -> Path:
    """获取 Loops 文件路径"""
    basename = SAMPLE_BASENAMES.get(sample, f"{sample}_1000")
    return BASE_5_1 / "loop" / sample / f"{basename}.10k.loops.txt"


def setup_logging(output_dir: Path, comparison: str):
    """配置日志"""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"6_1_{comparison}.log"
    logger = logging.getLogger(f"6_1_{comparison}")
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


def require_inputs(*paths: Path):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")


def run_analysis(analyze, run_mode, plot_data, plot_prefix, **kwargs):
    if run_mode == 'plot':
        require_inputs(plot_data)
    outputs = []
    if run_mode in ('all', 'compute'):
        outputs.append(plot_data)
    if run_mode in ('all', 'plot'):
        outputs.extend(Path(f"{plot_prefix}.{ext}") for ext in ('png', 'svg'))

    before = {path: path.stat().st_mtime_ns for path in outputs if path.is_file()}
    analyze(run_mode=run_mode, **kwargs)
    for path in outputs:
        if not path.is_file() or path.stat().st_mtime_ns == before.get(path):
            raise RuntimeError(f"未生成预期的输出文件: {path}")


def run_compartment_diff(treatment: str, control: str, comparison: str, output_dir: Path,
                         logger: logging.Logger, run_mode: str = 'all'):
    """运行 Compartment 差异分析"""
    treatment_name = get_display_name(treatment)
    control_name = get_display_name(control)

    logger.info(f"\n{'='*60}")
    logger.info(f"1. Compartment 差异分析: {treatment_name} vs {control_name}")
    logger.info(f"{'='*60}")

    control_e1_path = get_compartment_path(control)
    treatment_e1_path = get_compartment_path(treatment)

    if run_mode != 'plot':
        require_inputs(control_e1_path, treatment_e1_path)

    compartment_output = output_dir / comparison / "compartment"
    run_analysis(
        analyze_compartment,
        run_mode,
        compartment_output / 'compartment_plot_data.tsv',
        compartment_output / f'compartment_{comparison}_scatter',
        comparison=comparison,
        output_root=str(output_dir / comparison),
        control_e1_path=str(control_e1_path),
        treatment_e1_path=str(treatment_e1_path)
    )

    logger.info(f"  ✅ Compartment 差异分析完成")
    return True


def run_tad_diff(treatment: str, control: str, comparison: str, output_dir: Path,
                 logger: logging.Logger, run_mode: str = 'all'):
    """运行 TAD 边界差异分析"""
    treatment_name = get_display_name(treatment)
    control_name = get_display_name(control)

    logger.info(f"\n{'='*60}")
    logger.info(f"2. TAD 边界差异分析: {treatment_name} vs {control_name}")
    logger.info(f"{'='*60}")

    success = True
    tad_output = output_dir / comparison / 'tad_boundary'
    comparison_clean = comparison.replace('--', '_')
    for window_mult in WINDOW_MULTIPLES:
        actual_window = get_actual_window(window_mult)
        window_str = f"{window_mult}b"

        logger.info(f"\n  窗口 {window_str} ({actual_window//1000}kb)...")

        control_boundaries_path = get_tad_boundaries_path(control, window_mult)
        treatment_boundaries_path = get_tad_boundaries_path(treatment, window_mult)

        try:
            if run_mode != 'plot':
                require_inputs(control_boundaries_path, treatment_boundaries_path)
            window_output = tad_output / window_str
            run_analysis(
                analyze_single_comparison_window,
                run_mode,
                window_output / 'tad_plot_data.tsv',
                window_output / f'tad_{comparison_clean}_{window_str}_stacked_bar',
                comparison=comparison,
                window_mult=window_mult,
                output_root=str(tad_output),
                treatment_boundaries_path=str(treatment_boundaries_path),
                control_boundaries_path=str(control_boundaries_path),
                treatment_name=treatment_name,
                control_name=control_name,
            )
        except Exception as exc:
            logger.error(f"    ❌ 窗口 {window_str} 失败: {exc}")
            success = False
            continue

        logger.info(f"    ✅ 窗口 {window_str} 完成")

    return success


def run_loop_diff(treatment: str, control: str, comparison: str, output_dir: Path,
                  logger: logging.Logger, run_mode: str = 'all'):
    """运行 Loops 差异分析"""
    treatment_name = get_display_name(treatment)
    control_name = get_display_name(control)

    logger.info(f"\n{'='*60}")
    logger.info(f"3. Loops 差异分析: {treatment_name} vs {control_name}")
    logger.info(f"{'='*60}")

    control_loop_path = get_loop_path(control)
    treatment_loop_path = get_loop_path(treatment)

    if run_mode != 'plot':
        require_inputs(control_loop_path, treatment_loop_path)

    loop_output = output_dir / comparison / "loops"
    comparison_clean = comparison.replace('--', '_')
    run_analysis(
        analyze_single_comparison_loops,
        run_mode,
        loop_output / 'loops_plot_data.tsv',
        loop_output / f'loops_{comparison_clean}_stacked_bar',
        comparison=comparison,
        output_root=str(output_dir / comparison),
        control_loops_path=str(control_loop_path),
        treatment_loops_path=str(treatment_loop_path)
    )

    logger.info(f"  ✅ Loops 差异分析完成")
    return True


def main():
    parser = argparse.ArgumentParser(description="差异分析(Compartment + TAD + Loops)")
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录,默认: demo/output/5_1_primary_analysis_template/4_differential')
    parser.add_argument('--run_mode', type=str, default='all', choices=['all', 'compute', 'plot'],
                       help='运行模式: all=计算+绘图, compute=只计算, plot=只绘图')
    args = parser.parse_args()

    if args.output_dir is None:
        output_dir = BASE_5_1.parent / "4_differential"
    else:
        output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"差异分析(Compartment + TAD + Loops)")
    print(f"{'='*70}")
    print(f"输出目录: {output_dir}")
    print(f"运行模式: {args.run_mode}")
    print(f"比较组: {COMPARISONS}")
    print(f"{'='*70}")

    success = True
    for treatment, control in COMPARISONS:
        comparison = f"{treatment}--{control}"  # 用 sample ID 拼,不受 SAMPLE_DISPLAY_NAMES 影响

        print(f"\n处理比较组: {comparison}")

        logger = setup_logging(output_dir, comparison)

        logger.info(f"=" * 60)
        logger.info(f"开始差异分析: {comparison}")
        logger.info(f"=" * 60)

        comparison_success = True
        for name, run_diff in (
            ('Compartment', run_compartment_diff),
            ('TAD', run_tad_diff),
            ('Loops', run_loop_diff),
        ):
            try:
                if not run_diff(treatment, control, comparison, output_dir, logger, args.run_mode):
                    comparison_success = False
            except Exception as exc:
                logger.error(f"{name} 差异分析失败: {exc}")
                comparison_success = False
        success = success and comparison_success

        logger.info(f"\n{'='*60}")
        logger.info("差异分析完成!" if comparison_success else "差异分析失败")
        logger.info(f"输出目录: {output_dir / comparison}")
        logger.info(f"{'='*60}")

    print(f"\n{'='*70}")
    print("✅ 全部差异分析完成!" if success else "❌ 部分差异分析失败")
    print(f"输出目录: {output_dir}")
    print(f"{'='*70}")
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
