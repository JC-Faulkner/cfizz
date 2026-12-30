"""
Compartment visualization module for cfizz package.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import Normalize

from .plot_style import (
    setup_plot_style,
    calculate_heatmap_layout,
    setup_axes,
    add_coordinate_labels,
    add_bar_coordinates,
    setup_diff_colorbar,
    log2_and_mask,
    save_figure,
)

from cfizz.analyze.compartment import process_compartment
from cfizz.io.identifiers import read_chromosome
from cfizz.io.paths import resolution_label


def calculate_chromosome_data(
    mcool_path: str,
    chrom: str,
    resolution: int,
    fasta_path: str,
    output_dir: str,
    sample_name: str = "sample",
    n_eigs: int = 3,
    force_recompute: bool = False,
    load_only: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray]:
    from cfizz.io.paths import compartment as compartment_paths

    paths = compartment_paths(sample_name, output_dir, chrom, resolution)
    eig_file = paths["eig_tsv"]
    oe_file = paths["oe_npy"]

    def _load_cached():
        eig_df = pd.read_csv(eig_file, sep='\t', converters={'chrom': read_chromosome})
        return eig_df[eig_df['chrom'] == chrom].copy(), np.load(oe_file)

    # Only load_only bypasses source and parameter validation.
    if load_only:
        if os.path.exists(eig_file) and os.path.exists(oe_file):
            print(f"\n[load_only] 加载已有计算结果: {output_dir}")
            try:
                return _load_cached()
            except Exception as e:
                raise FileNotFoundError(
                    f"load_only 模式：无法加载 {eig_file} 或 {oe_file}: {e}"
                )
        raise FileNotFoundError(
            f"load_only 模式：文件不存在 - {eig_file} 或 {oe_file}"
        )

    print(f"\n开始计算 compartment...")
    eig_df = process_compartment(
        mcool_path=mcool_path,
        resolution=resolution,
        fasta_path=fasta_path,
        output_dir=output_dir,
        n_eigs=n_eigs,
        sample_name=sample_name,
        force_recompute=force_recompute,
    )
    
    print(f"\n开始计算 O/E 矩阵...")
    from cfizz.analyze.oe import load_or_compute_oe_matrix
    oe_matrix, oe_metadata = load_or_compute_oe_matrix(
        mcool_path=mcool_path,
        chrom=chrom,
        resolution=resolution,
        output_dir=output_dir,
        sample_name=sample_name,
        balance=False,
        force_recompute=force_recompute
    )
    
    print("\n=== O/E 标准化矩阵统计信息 ===")
    for key, value in oe_metadata.get('stats', {}).items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    
    return eig_df[eig_df['chrom'] == chrom].copy(), oe_matrix


def plot_heatmap_with_e1(
    oe_matrix: np.ndarray,
    e1_df: pd.DataFrame,
    chrom: str,
    start: int,
    end: int,
    output_prefix: str,
    vmin: float = -2,
    vmax: float = 2,
    cmap: Optional[LinearSegmentedColormap] = None,
    plot_size: float = 4.0,
    bar_height_ratio: float = 0.3
):
    """
    绘制 O/E 热图 + E1 柱状图
    
    Args:
        oe_matrix: O/E 矩阵
        e1_df: E1 主成分 DataFrame
        chrom: 染色体名称
        start: 起始位置
        end: 结束位置
        output_prefix: 输出文件前缀
        vmin: 颜色范围最小值
        vmax: 颜色范围最大值
        cmap: 颜色映射
        plot_size: 单个子图的基础尺寸（单位：cm）
        bar_height_ratio: 柱状图高度与热图高度的比例
    """
    print("\n=== 数据检查信息 ===")
    print(f"O/E 矩阵形状: {oe_matrix.shape}")
    print(f"E1 数据框形状: {e1_df.shape}")
    
    na_count = e1_df['E1'].isna().sum()
    if na_count > 0:
        print(f"警告：E1 数据中存在 {na_count} 个空值")
        print("空值保留为绘图空缺")
    
    if oe_matrix.shape != (len(e1_df), len(e1_df)):
        raise ValueError("O/E matrix and E1 track must share the same complete bin axis")
    
    setup_plot_style()
    
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list('custom_coolwarm', ['blue', 'white', 'red'])
        cmap = cmap.with_extremes(bad='#EEEEEE')
    
    layout = calculate_heatmap_layout(
        n_plots=1,
        plot_size=plot_size,
        has_bar=True,
        bar_height_ratio=bar_height_ratio,
        margin_bottom=0.4
    )
    
    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))
    
    ax_heat = fig.add_axes([
        layout['margin_left_relative'],
        layout['margin_bottom_relative'] + layout['bar_height_relative'] + layout['gap_relative'],
        layout['plot_width'],
        layout['plot_height']
    ])
    
    masked_matrix = log2_and_mask(oe_matrix)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    sc = ax_heat.imshow(masked_matrix, cmap=cmap, aspect='auto', interpolation='none', norm=norm)
    
    xmin, xmax, ymin, ymax = setup_axes(ax_heat)
    
    if all(v is not None for v in [start, end, chrom]):
        add_coordinate_labels(ax_heat, xmin, xmax, ymin, ymax, start, end, chrom, fontsize=5)
    
    setup_diff_colorbar(
        fig=fig,
        sc=sc,
        vmin=vmin,
        vmax=vmax,
        colorbar_left=layout['colorbar_left'],
        colorbar_bottom=0.8,
        colorbar_width=layout['colorbar_width_relative'],
        colorbar_height=0.15,
        max_label=str(vmax),
        min_label=str(vmin),
        label_text='log2(obs/exp)',
        tick_fontsize=5,
        label_fontsize=5
    )
    
    ax_bar = fig.add_axes([
        layout['margin_left_relative'],
        0,
        layout['plot_width'],
        layout['bar_height_relative']
    ])
    
    x = np.arange(len(e1_df))
    colors = ['red' if v > 0 else 'blue' for v in e1_df['E1']]
    ax_bar.bar(x, e1_df['E1'], width=1.0, color=colors, edgecolor='none')
    
    ax_bar.set_xlim(-0.5, len(e1_df) - 0.5)
    
    setup_axes(ax_bar)
    
    add_bar_coordinates(ax_bar, show_labels=True, fontsize=5, label="EV1")
    
    save_figure(fig, output_prefix)


def plot_compartment(
    eig_tsv_path: str,
    oe_npy_path: str,
    output_dir: str,
    chrom: str,
    start_pos: int = 0,
    end_pos: Optional[int] = None,
    resolution: int = 100000,
    vmin: float = -2,
    vmax: float = 2,
    sample_name: str = "sample",
    plot_size: float = 4.0,
    bar_height_ratio: float = 0.3
) -> Dict[str, Any]:
    """
    读取预计算的 eigenvector.tsv 和 oe.npy，绘制单样本指定区间的区室图。
    
    Parameters
    ----------
    eig_tsv_path : str
        预计算的 eigenvector.{sample}.{res}.tsv 路径。
    oe_npy_path : str
        预计算的 {sample}_{chrom}_{res}.oe.npy 路径
    output_dir : str
        输出目录(自动 mkdir)
    chrom : str
        染色体号
    start_pos : int
        起始位置(bp),默认 0
    end_pos : int
        结束位置(bp),默认 None 表示整条 chr
    resolution : int
        分辨率(bp),用于 bin 计算
    vmin, vmax : float
        颜色条范围
    sample_name : str
        用于文件名
    plot_size : float
        图形尺寸(cm),默认 4.0
    bar_height_ratio : float
        E1 柱状图高度与热图高度的比例
    
    Returns
    -------
    Dict[str, str] : {'status', 'output_file', ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    
    result = slice_compartment_region((
        eig_tsv_path, oe_npy_path, sample_name, 0,
        chrom, resolution, start_pos, end_pos, output_dir, 3
    ))
    if result['status'] != 'success':
        return {**result, 'chrom': chrom, 'resolution': resolution, 'output_file': None}
    start_pos, end_pos = result['extent']
    res_str = resolution_label(resolution)
    start_str = resolution_label(start_pos) if start_pos else "0k"
    end_str = resolution_label(end_pos)
    output_prefix = os.path.join(output_dir, f"{sample_name}_{chrom}_{res_str}_{start_str}-{end_str}")
    
    plot_heatmap_with_e1(
        oe_matrix=result['oe_matrix'],
        e1_df=result['eig_df'],
        chrom=chrom,
        start=start_pos,
        end=end_pos,
        output_prefix=output_prefix,
        vmin=vmin, vmax=vmax,
        plot_size=plot_size,
        bar_height_ratio=bar_height_ratio
    )

    return {
        'status': result['status'],
        'output_file': f"{output_prefix}.png",
        'sample_name': sample_name,
        'chrom': chrom,
        'region': f"{start_pos}-{end_pos}",
        'resolution': resolution
    }


def plot_eigenvector(
    eigenvector_data: pd.DataFrame,
    chrom: str,
    start: int,
    end: int,
    resolution: int,
    eig_column: str = "E1",
    color_up: str = "#E41A1C",
    color_down: str = "#377EB8",
    figsize: Tuple[float, float] = (10, 2),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    dpi: int = 300
) -> plt.Figure:
    """
    绘制特征向量轨道图
    
    Parameters
    ----------
    eigenvector_data : pd.DataFrame
        DataFrame with columns [chrom, start, end, E1, ...]
    chrom : str
        染色体名称
    start : int
        起始位置（bp）
    end : int
        结束位置（bp）
    resolution : int
        分辨率（bp）
    eig_column : str
        特征向量列名
    color_up : str
        正值颜色（A compartment）
    color_down : str
        负值颜色（B compartment）
    figsize : tuple
        图形大小
    title : str, optional
        标题
    save_path : str, optional
        保存路径
    dpi : int
        分辨率
        
    Returns
    -------
    fig : plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    region_data = eigenvector_data[
        (eigenvector_data['chrom'] == chrom) &
        (eigenvector_data['start'] >= start) &
        (eigenvector_data['end'] <= end)
    ].copy()
    
    if len(region_data) == 0:
        raise ValueError(f"No data found for {chrom}:{start}-{end}")
    
    region_data[eig_column] = region_data[eig_column].fillna(0)
    
    x = np.arange(len(region_data))
    values = region_data[eig_column].values
    colors = np.where(values > 0, color_up, color_down)
    
    ax.bar(x, values, width=1.0, color=colors, edgecolor='none')
    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')
    
    ax.set_xlim(-0.5, len(region_data) - 0.5)
    ax.set_xlabel(f'{chrom} position (bins)', fontsize=10)
    ax.set_ylabel('E1', fontsize=10)
    
    if title:
        ax.set_title(title)
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    
    return fig


def slice_compartment_region(args):
    """
    读取预计算的特征向量 TSV 和 O/E 矩阵，提取与目标区间相交的 bin。

    返回区间数据和样本索引 idx，供并行处理后恢复顺序。单样本读取错误随结果返回。
    """
    # 兼容旧调用方式(10 个参数)
    if len(args) == 10:
        eig_tsv_path, oe_npy_path, sample_name, idx, chrom, resolution, start_pos, end_pos, output_dir, n_eigs = args
    else:
        # Accept the deprecated force_recompute field without triggering a solve.
        eig_tsv_path, oe_npy_path, sample_name, idx, chrom, resolution, start_pos, end_pos, output_dir, n_eigs, _force_recompute_unused = args
    
    try:
        eig_df = pd.read_csv(eig_tsv_path, sep='\t', converters={'chrom': read_chromosome})
        oe_matrix = np.load(oe_npy_path, mmap_mode='r', allow_pickle=False)
        if oe_matrix.ndim != 2 or oe_matrix.shape[0] != oe_matrix.shape[1]:
            raise ValueError("O/E matrix must be square")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        # Use every bin overlapping [start, end), including a partial last bin.
        n = oe_matrix.shape[0]
        start_pos = max(0, start_pos) if start_pos is not None else 0
        end_pos = min(n * resolution, end_pos) if end_pos is not None else n * resolution
        if start_pos >= end_pos:
            raise ValueError("Requested region does not overlap the matrix")
        lo = start_pos // resolution
        hi = (end_pos + resolution - 1) // resolution
        region_eig_df = eig_df.loc[
            (eig_df['chrom'] == chrom) & (eig_df['start'] < end_pos)
            & (eig_df['end'] > start_pos)
        ].copy()
        starts = np.arange(lo, hi) * resolution
        ends = region_eig_df['end'].to_numpy()
        if (not np.array_equal(region_eig_df['start'].to_numpy(), starts)
                or not np.array_equal(ends[:-1], starts[:-1] + resolution)
                or not starts[-1] < ends[-1] <= starts[-1] + resolution
                or (hi < n and ends[-1] != starts[-1] + resolution)):
            raise ValueError("O/E matrix and E1 track disagree on the requested bin axis")
        # Detach the small slice so the full chromosome mapping can close.
        region_oe_matrix = np.array(oe_matrix[lo:hi, lo:hi], copy=True)

        return {
            'status': 'success',
            'eig_df': region_eig_df,
            'extent': (int(starts[0]), int(ends[-1])),
            'oe_matrix': region_oe_matrix,
            'sample_name': sample_name,
            'idx': idx
        }
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e),
            'sample_name': sample_name,
            'idx': idx
        }


def plot_multi_compartment(
    results: List[Dict[str, Any]],
    output_prefix: str,
    vmin: float = -2,
    vmax: float = 2,
    plot_size: float = 3.0,
    bar_height_ratio: float = 0.3,
    start_pos: Optional[int] = None,
    end_pos: Optional[int] = None,
    chrom: Optional[str] = None,
    group_name: Optional[str] = None
) -> None:
    """
    将 slice_compartment_region 的结果按样本并排绘制为 O/E 热图和 E1 柱状图。
    """
    n_samples = len(results)
    layout = calculate_heatmap_layout(
        n_plots=n_samples,
        plot_size=plot_size,
        has_bar=True,
        bar_height_ratio=bar_height_ratio,
        margin_bottom=0.3,
        n_cols=n_samples,
        n_rows=1
    )
    
    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))
    
    setup_plot_style()
    
    cmap = LinearSegmentedColormap.from_list('custom_coolwarm', ['blue', 'white', 'red'])
    cmap = cmap.with_extremes(bad='#EEEEEE')
    
    e1_max = None
    for result in results:
        if result['status'] == 'success':
            current_max = max(abs(result['eig_df']['E1'].min()), abs(result['eig_df']['E1'].max()))
            if np.isfinite(current_max) and current_max > (e1_max or 0):
                e1_max = current_max
    
    # 向上取 0.5 的整数倍
    if e1_max is not None:
        e1_max = np.ceil(e1_max * 2) / 2
    
    sc = None
    for result in results:
        if result['status'] == 'success':
            idx = result['idx']
            sample_name = result['sample_name']
            
            col = idx
            
            ax_heat = fig.add_axes([
                layout['margin_left_relative'] + col * (layout['plot_width'] + layout['gap_relative']),
                layout['margin_bottom_relative'] + layout['bar_height_relative'] + layout['gap_relative'],
                layout['plot_width'],
                layout['plot_height']
            ])
            
            masked_matrix = log2_and_mask(result['oe_matrix'])
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
            sc = ax_heat.imshow(masked_matrix, cmap=cmap, aspect='auto', interpolation='none', norm=norm)
            
            xmin, xmax, ymin, ymax = setup_axes(ax_heat)
            
            if idx == 0 and all(v is not None for v in [start_pos, end_pos, chrom]):
                add_coordinate_labels(ax_heat, xmin, xmax, ymin, ymax, start_pos, end_pos, chrom, fontsize=5)
            
            ax_heat.text(0.5, 1.02, sample_name, 
                        transform=ax_heat.transAxes, ha='center', va='bottom', fontsize=5)
            
            ax_bar = fig.add_axes([
                layout['margin_left_relative'] + col * (layout['plot_width'] + layout['gap_relative']),
                0,
                layout['plot_width'],
                layout['bar_height_relative']
            ])
            
            x = np.arange(len(result['eig_df']))
            colors = ['red' if v > 0 else 'blue' for v in result['eig_df']['E1']]
            ax_bar.bar(x, result['eig_df']['E1'], width=1.0, color=colors, edgecolor='none')
            
            ax_bar.set_xlim(-0.5, len(result['eig_df']) - 0.5)
            setup_axes(ax_bar)
            
            if e1_max is not None:
                ax_bar.set_ylim(-e1_max, e1_max)
            
            add_bar_coordinates(ax_bar, show_labels=(idx==0), fontsize=5, label="EV1")
    
    if sc is not None:
        setup_diff_colorbar(
            fig=fig,
            sc=sc,
            vmin=vmin,
            vmax=vmax,
            colorbar_left=layout['colorbar_left'],
            colorbar_bottom=0.8,
            colorbar_width=layout['colorbar_width_relative'],
            colorbar_height=0.15,
            max_label=str(vmax),
            min_label=str(vmin),
            label_text='log2(obs/exp)',
            tick_fontsize=5,
            label_fontsize=5
        )
    
    if group_name and group_name not in output_prefix:
        save_figure(fig, f"{output_prefix}_{group_name}")
    else:
        save_figure(fig, output_prefix)


def generate_multi_compartment(
    eig_tsv_paths: List[str],
    oe_npy_paths: List[str],
    output_dir: str,
    sample_names: List[str],
    chrom: str = "chr8",
    resolution: int = 100000,
    start_pos: Optional[int] = None,
    end_pos: Optional[int] = None,
    n_eigs: int = 3,
    vmin: float = -2,
    vmax: float = 2,
    plot_size: float = 3.0,
    bar_height_ratio: float = 0.3,
    group_name: Optional[str] = None,
    max_workers: int = 1
) -> Dict[str, Any]:
    """
    并行读取各样本预计算的 eigenvector.tsv 和 oe.npy，绘制指定区间的区室图。
    
    Parameters
    ----------
    eig_tsv_paths : List[str]
        预计算的 eigenvector.{sample}.{res}.tsv 路径列表(每个 sample 一个)
    oe_npy_paths : List[str]
        预计算的 npy 路径列表(每个 sample 一个)
    output_dir : str
        输出目录
    sample_names : List[str]
        样本名称列表(长度 = len(eig_tsv_paths))
    chrom : str
        染色体号
    resolution : int
        分辨率(bp)
    start_pos, end_pos : int
        区域范围(默认 None = 整条 chr)
    n_eigs : int
        保留兼容,实际不再使用
    vmin, vmax : float
        颜色条范围
    plot_size : float
        多 sample 折中尺寸(cm),默认 3.0
    bar_height_ratio : float
        E1 柱状图高度比例
    group_name : str
        输出文件名前缀(用于多 sample 区分)
    max_workers : int
        保留兼容,切片是纯 IO,几乎不需要并行
    
    Returns
    -------
    Dict[str, Any] : {'status', 'output_prefix', 'results'}
    """
    from concurrent.futures import ThreadPoolExecutor
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not eig_tsv_paths or not (len(eig_tsv_paths) == len(oe_npy_paths) == len(sample_names)):
        raise ValueError("Provide one E1 track and O/E matrix per sample")

    args = [
        (eig_tsv_paths[i], oe_npy_paths[i], sample_names[i], i, chrom, resolution,
         start_pos, end_pos, output_dir, n_eigs)
        for i in range(len(eig_tsv_paths))
    ]
    
    # Threads share the read-only slice inputs while waiting for disk I/O.
    if max_workers == 1:
        results = [slice_compartment_region(a) for a in args]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(slice_compartment_region, args))
    
    results.sort(key=lambda x: x['idx'])
    extents = {r['extent'] for r in results if r['status'] == 'success'}
    if not extents:
        return {'status': 'error', 'output_prefix': None, 'results': results}
    if len(extents) > 1:
        raise ValueError("Compartment plots require the same genomic interval across samples")
    start_pos, end_pos = extents.pop()
    
    res_str = resolution_label(resolution)
    start_str = resolution_label(start_pos) if start_pos else "0k"
    end_str = resolution_label(end_pos)
    group_prefix = f"{group_name}_" if group_name else ""
    output_prefix = os.path.join(output_dir, f'{group_prefix}multi_compartment_{res_str}_{chrom}_{start_str}-{end_str}')
    
    plot_multi_compartment(
        results=results,
        output_prefix=output_prefix,
        vmin=vmin, vmax=vmax,
        plot_size=plot_size,
        bar_height_ratio=bar_height_ratio,
        start_pos=start_pos, end_pos=end_pos,
        chrom=chrom, group_name=group_name
    )
    
    return {
        'status': 'success' if all(r['status'] == 'success' for r in results) else 'partial',
        'output_prefix': output_prefix,
        'results': results
    }


