"""
APA (Aggregate Peak Analysis) end-to-end visualization module.
"""
from matplotlib import rc_context
from cfizz.config import DEFAULT_PLOT_STYLE
import os
import numpy as np
import pandas as pd
from cfizz.io.cooler import open_cooler
from cfizz.io.paths import cooler_basename
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from multiprocessing import Pool, cpu_count
from tempfile import SpooledTemporaryFile
from itertools import islice
from typing import List, Tuple, Dict, Optional
from scipy.special import ndtr

from cfizz.io.loops import read_loops
from cfizz.viz.heatmap import (
    plot_single_heatmap, 
    plot_multi_heatmap,
    calculate_heatmap_layout,
    get_matrix_range,
    setup_axes,
    setup_colorbar
)
from cfizz.viz.layout import (
    setup_plot_style,
    save_figure_multi_format
)

def extract_apa_submatrix(matrix: np.ndarray, positions: List[Tuple[int, int]], window: int = 5) -> List[np.ndarray]:
    """提取APA子矩阵

    Args:
        matrix: 接触矩阵
        positions: 位置列表，每个元素为(start, end)坐标对
        window: 窗口大小

    Returns:
        子矩阵列表
    """
    submatrices = []
    for si, ei in positions:
        if si > ei:
            si, ei = ei, si
        submatrix = matrix[si-window:si+window+1, ei-window:ei+window+1]
        if submatrix.shape == (2*window+1, 2*window+1):
            submatrices.append(submatrix)
    return submatrices



def _default_apa_label(balance: bool) -> str:
    """
    根据 balance 状态返回 APA colorbar 的默认 label.

    与 5_3 TAD pileup 用的 cbar_label 文案保持完全一致, 让两个累计图视觉对齐.

    Parameters
    ----------
    balance : bool
        True → 使用平衡矩阵 (normalized contacts), 文案 'mean normalized contacts'.
        False → 使用 raw counts, 文案 'mean contacts'.

    Returns
    -------
    label : str
    """
    return 'mean normalized contacts' if balance else 'mean contacts'


def _apply_apa_color_scale(matrix, color_scale):
    """
    对 APA 累计矩阵应用 color_scale 变换.

    与 compute_apa_oe_pileup_multi 内部的 color_scale 处理语义一致 —
    linear 直接显示, log10/log2 对数压缩.

    Notes
    -----
    与 viz/pileup.py 同样的 filled(1e-10) 兜底策略 — 0 值在 log 变换后变 -10.
    raw + sum + log 路径 caller 需自行传 vmin=0 规避.
    """
    if color_scale == 'linear':
        return matrix
    if color_scale == 'log2':
        return np.log2(np.ma.masked_less_equal(matrix, 0).filled(1e-10))
    if color_scale in ('log10', 'log10_linear'):
        return np.log10(np.ma.masked_less_equal(matrix, 0).filled(1e-10))
    raise ValueError(
        f"_apply_apa_color_scale: color_scale 必须是 'linear' / 'log2' / 'log10' / 'log10_linear', "
        f"实得 {color_scale!r}"
    )


def analyze_apa(
    submatrices: List[np.ndarray],
    window: int = 5,
    corner_size: int = 3,
    method: str = 'mean'
) -> Tuple[np.ndarray, float, float, float, float]:
    """
    汇总 APA 窗口并计算中心相对背景的富集分数。

    Args:
        submatrices: 子矩阵列表
        window: 中心点坐标（如5）
        corner_size: 角落区域大小（如3）
        method: 子矩阵累积方式, 'mean' / 'median' / 'sum', 默认 'mean'.

    Returns:
        avg: 累计信号矩阵（按 method 聚合）
        score: APA分数（中心点/左下角均值）
        z: z分数
        p: p值
        maxi: 最大值（右上角均值*5）

    Notes
    -----
    1/99% 异常值截断逻辑保留: per-loop 子矩阵均值先做 p1/p99 截断再聚合。
    score/z/p/maxi 仍然基于聚合后的 avg 矩阵计算（语义不变）。
    """
    return _trimmed_apa(iter(submatrices), window, corner_size, method)[0]


def _trimmed_apa(snippets, window, corner_size, method):
    """Apply global percentile trimming with one extraction per window.

    Retain a scalar per loop and spill larger stacks to temporary storage.
    Exact medians still need all selected snippets in memory.
    """
    method = method.lower()
    if method not in ("mean", "median", "sum"):
        raise ValueError(f"Unsupported method: {method}")
    means = []
    shape = (2 * window + 1,) * 2
    size = int(np.prod(shape)) * 8
    with SpooledTemporaryFile(max_size=32 * 1024**2) as data:
        for arr in snippets:
            if arr is None:
                continue
            if arr.shape != shape:
                raise ValueError(f"Expected an APA window of shape {shape}")
            means.append(np.mean(arr))
            data.write(np.asarray(arr, dtype=np.float64).tobytes())
        if not means:
            return (None, 0, 0, 1, 0), 0
        means = np.asarray(means)
        lo, hi = np.percentile(means, [1, 99])
        keep = (means > lo) & (means < hi)
        # Tiny or tied sets can have no observations strictly inside p1..p99.
        if not keep.any():
            keep = np.isfinite(means)
        if not keep.any():
            raise ValueError("No finite APA windows")
        data.seek(0)
        selected = [] if method == "median" else None
        avg = np.zeros(shape)
        for include in keep:
            if not include:
                data.seek(size, os.SEEK_CUR)
                continue
            arr = np.frombuffer(data.read(size), dtype=np.float64).reshape(shape)
            if selected is None:
                avg += arr
            else:
                selected.append(arr)
        if method == "mean":
            avg /= keep.sum()
        elif method == "median":
            avg = np.median(selected, axis=0)

    # 背景（左下角）
    lowerpart = avg[-corner_size:, :corner_size]
    upperpart = avg[:corner_size, -corner_size:]
    center_value = avg[window, window]

    score = center_value / lowerpart.mean() if lowerpart.mean() != 0 else 0
    z = (center_value - lowerpart.mean()) / lowerpart.std() if lowerpart.std() != 0 else 0
    p = 1 - ndtr(z)
    maxi = upperpart.mean() * 5

    return (avg, score, z, p, maxi), len(means)

def extract_submatrix_for_loop(args):
    """为单个loop提取子矩阵的辅助函数
    
    Args:
        args: 包含所有必要参数的元组
            (mcool_path, loop, resolution, window, min_distance, balance)
    
    Returns:
        子矩阵或None（如果提取失败）
    """
    mcool_path, loop, resolution, window, min_distance, balance = args
    
    chrom = loop["chrom1"]
    if loop.get("chrom2", chrom) != chrom:
        return None
    x, y = sorted((int(loop["start1"]) // resolution, int(loop["start2"]) // resolution))
    if y - x < min_distance or x < window:
        return None
    clr = open_cooler(mcool_path, resolution)
    lo, hi = clr.extent(chrom)
    if y + window >= hi - lo:
        return None
    # Read only the anchor rectangle, even when the loop spans megabases.
    matrix = clr.matrix(balance=balance, sparse=False)
    snippet = matrix[lo+x-window:lo+x+window+1, lo+y-window:lo+y+window+1]
    snippet[np.isnan(snippet)] = 0
    return snippet


def _loop_windows(path, loops, resolution, window, min_distance, balance, n_processes):
    # Fail before starting workers on a mismatched map or URI.
    uri = open_cooler(path, resolution).uri
    tasks = ((uri, row, resolution, window, min_distance, balance) for _, row in loops.iterrows())
    workers = min(len(loops), n_processes if n_processes is not None else min(cpu_count(), 8))
    if workers <= 1:
        yield from map(extract_submatrix_for_loop, tasks)
        return
    with Pool(workers) as pool:
        while True:
            batch = list(islice(tasks, workers * 8))
            if not batch:
                break
            yield from pool.imap(extract_submatrix_for_loop, batch)


def plot_apa_heatmap_visualization(
    matrix: np.ndarray,
    vmin: float = None,
    vmax: float = None,
    cmap: str = 'Reds',
    dpi: int = 200,
    balance: bool = False,
    cbar_label: Optional[str] = None,
    color_scale: str = 'linear',
) -> plt.Figure:
    """绘制APA热图

    Args:
        matrix: APA分析得到的平均信号矩阵
        vmin: 颜色条最小值
        vmax: 颜色条最大值
        cmap: 颜色映射名称
        dpi: 图片分辨率
        balance: 是否使用平衡矩阵
        cbar_label: 颜色条标签. None → 按 balance 自动选
                    (True → 'mean normalized contacts', False → 'mean contacts')
        color_scale: 颜色变换, 'linear' / 'log2' / 'log10' / 'log10_linear', 默认 'linear'.
                    在 imshow 前对 matrix 应用, 影响显示数值范围.

    Returns:
        matplotlib.figure.Figure: 包含热图的图形对象
    """
    if isinstance(cmap, str):
        cmap = plt.colormaps[cmap]

    layout = calculate_heatmap_layout(n_plots=1, plot_size=4.0)

    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))

    ax = fig.add_axes([layout['margin_left']/layout['total_width'],
                      layout['margin_bottom']/layout['total_height'],
                      layout['plot_width'],
                      layout['plot_height']])

    matrix_disp = _apply_apa_color_scale(matrix, color_scale)

    # 获取矩阵范围 — 必须从 matrix_disp 派生, 否则 vmin/vmax 与显示数据尺度不一致
    vmin, vmax = get_matrix_range(matrix_disp, vmin, vmax)

    sc = ax.imshow(matrix_disp, cmap=cmap, aspect='auto', interpolation='none',
                  vmax=vmax, vmin=vmin)

    setup_axes(ax)

    setup_colorbar(
        fig=fig,
        sc=sc,
        vmin=vmin,
        vmax=vmax,
        balance=balance,
        colorbar_left=layout['colorbar_left'],
        colorbar_bottom=0.75,
        colorbar_width=layout['colorbar_width_relative'],
        colorbar_height=0.15,
        label_fontsize=6,
        tick_fontsize=5,
        label=cbar_label if cbar_label is not None else _default_apa_label(balance)
    )

    return fig

def plot_apa_heatmap(
    mcool_path: str,
    loops_path: str,
    output_path: str,
    window: int = 5,
    corner_size: int = 3,
    min_distance: int = 10,
    resolution: int = 10000,
    vmin: float = None,
    vmax: float = None,
    cmap: str = 'Reds',
    dpi: int = 200,
    balance: bool = True,
    n_processes: int = None,
    method: str = 'mean',
    cbar_label: Optional[str] = None,
    color_scale: str = 'linear',
):
    """绘制APA热图

    Args:
        mcool_path: mcool文件路径
        loops_path: loops文件路径
        output_path: 输出图片路径
        window: 窗口大小
        corner_size: 角落区域大小
        min_distance: 最小距离（bin数）
        resolution: 分辨率
        vmin: 颜色条最小值
        vmax: 颜色条最大值
        cmap: 颜色映射名称
        dpi: 图片分辨率
        balance: 是否使用平衡矩阵
        n_processes: 并行处理的进程数，默认为None（使用CPU核心数）
        method: 子矩阵累积方式 'mean'/'median'/'sum', 默认 'mean'.
        cbar_label: 颜色条标签. None → 按 balance 自动选.
        color_scale: 颜色变换 'linear'/'log2'/'log10'/'log10_linear', 默认 'linear'.
    """
    loops_data = read_loops(loops_path)

    windows = _loop_windows(mcool_path, loops_data, resolution, window, min_distance,
                            balance, n_processes)
    (avg, score, z, p, maxi), count = _trimmed_apa(windows, window, corner_size, method)
    if not count:
        raise ValueError("No valid cis loops for APA")

    fig = plot_apa_heatmap_visualization(
        matrix=avg,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        dpi=dpi,
        balance=balance,
        cbar_label=cbar_label,
        color_scale=color_scale,
    )

    save_figure_multi_format(fig, output_path, dpi=dpi)

def calculate_multi_apa(
    mcool_paths: List[str],
    loops_paths: List[str],
    window: int = 7,
    corner_size: int = 3,
    min_distance: int = 10,
    resolution: int = 10000,
    balance: bool = True,
    n_processes: int = None,
    sample_names: List[str] = None,
    method: str = 'mean',
) -> Tuple[List[np.ndarray], List[float], List[str], List[int]]:
    """计算多个样本的APA分析结果

    Args:
        mcool_paths: mcool文件路径列表
        loops_paths: loops文件路径列表
        window: 窗口大小
        corner_size: 角落区域大小
        min_distance: 最小距离（bin数）
        resolution: 分辨率
        balance: 是否使用平衡矩阵
        n_processes: 并行处理的进程数，默认为None（使用CPU核心数）
        sample_names: 样本名称列表（可选）
        method: 子矩阵累积方式 'mean'/'median'/'sum', 默认 'mean'.

    Returns:
        all_avg_matrices: 所有样本的累计信号矩阵列表
        all_scores: 所有样本的APA分数列表
        sample_names: 样本名称列表
        all_loop_counts: 所有样本成功提取的loops数量列表
    """
    if sample_names is None:
        sample_names = []
        for path in mcool_paths:
            filename = os.path.basename(str(path).split("::", 1)[0])
            size = os.path.splitext(filename)[0].split('.')[-1]
            sample_names.append(size)

    n_samples = len(mcool_paths)

    if not n_samples or len(loops_paths) != n_samples or len(sample_names) != n_samples:
        raise ValueError("Expected one map, loop file and name per sample")

    all_avg_matrices = []
    all_scores = []
    all_loop_counts = []

    for i, (mcool_path, loops_path, sample_name) in enumerate(zip(mcool_paths, loops_paths, sample_names)):
        print(f"\n处理样本 {i+1}/{n_samples}: {sample_name}")

        loops_data = read_loops(loops_path)

        windows = _loop_windows(mcool_path, loops_data, resolution, window, min_distance,
                                balance, n_processes)
        (avg, score, z, p, maxi), count = _trimmed_apa(windows, window, corner_size, method)
        all_avg_matrices.append(avg)
        all_scores.append(score)
        all_loop_counts.append(count)

    return all_avg_matrices, all_scores, sample_names, all_loop_counts

def visualize_multi_apa(
    all_avg_matrices: List[np.ndarray],
    all_scores: List[float],
    sample_names: List[str],
    output_path: str,
    vmin: float = None,
    vmax: float = None,
    cmap: str = 'Reds',
    dpi: int = 200,
    balance: bool = True,
    plot_size: float = 2,
    loop_counts: List[int] = None,
    cbar_label: Optional[str] = None,
    color_scale: str = 'linear',
) -> None:
    """可视化多个样本的APA分析结果

    Args:
        all_avg_matrices: 所有样本的累计信号矩阵列表
        all_scores: 所有样本的APA分数列表
        sample_names: 样本名称列表
        output_path: 输出图片路径
        vmin: 颜色条最小值
        vmax: 颜色条最大值
        cmap: 颜色映射名称
        dpi: 图片分辨率
        balance: 是否使用平衡矩阵
        plot_size: 每个子图的大小
        loop_counts: 每个样本成功提取的loops数量列表（可选）
        cbar_label: 颜色条标签. None → 按 balance 自动选.
        color_scale: 颜色变换 'linear'/'log2'/'log10'/'log10_linear', 默认 'linear'.
    """
    if isinstance(cmap, str):
        cmap = plt.colormaps[cmap]

    setup_plot_style()
    n_samples = len(sample_names)
    n_cols = n_samples
    layout = calculate_heatmap_layout(n_plots=n_cols, plot_size=plot_size)

    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))

    # 计算所有矩阵的统一颜色范围 — 先应用 color_scale 变换再 derive, 避免 vmin/vmax 与显示数据尺度不一致
    all_disps = []
    for matrix in all_avg_matrices:
        if matrix is not None and not (isinstance(matrix, np.ndarray) and np.all(np.isnan(matrix))):
            all_disps.append(_apply_apa_color_scale(matrix, color_scale))
    all_values = np.concatenate([m.flatten() for m in all_disps]) if all_disps else np.array([])
    vmin, vmax = get_matrix_range(all_values, vmin, vmax)
    print(f"统一颜色范围: vmin={vmin:.4f}, vmax={vmax:.4f}")

    sc = None
    for i, (avg, score, sample_name) in enumerate(zip(all_avg_matrices, all_scores, sample_names)):
        loop_count = loop_counts[i] if loop_counts and i < len(loop_counts) else None

        col = i % n_cols
        row = i // n_cols

        left = layout['margin_left']/layout['total_width'] + col * (layout['plot_width'] + layout['hspace'])
        bottom = layout['margin_bottom']/layout['total_height'] + (layout['n_rows'] - 1 - row) * (layout['plot_height'] + layout['vspace'])

        ax = fig.add_axes([left, bottom, layout['plot_width'], layout['plot_height']])

        if avg is None or (isinstance(avg, np.ndarray) and np.all(np.isnan(avg))):
            ax.axis('off')
            title_text = f"{sample_name}\nno loops"
            if loop_count is not None:
                title_text += f"\n({loop_count} loops)"
            ax.set_title(title_text, fontsize=5, pad=2)
            if i == 0:
                ax.text(0.0, 1.01, "APA\nscore:", transform=ax.transAxes, fontsize=5, ha='left', va='bottom')
            continue

        avg_disp = _apply_apa_color_scale(avg, color_scale)
        sc = ax.imshow(avg_disp, cmap=cmap, aspect='auto', interpolation='none',
                      vmax=vmax, vmin=vmin)

        setup_axes(ax)

        title_text = f"{sample_name}\n{score:.4g}"
        if loop_count is not None:
            title_text += f"\n({loop_count} loops)"
        ax.set_title(title_text, fontsize=5, pad=2)
        if i == 0:
            ax.text(0.0, 1.01, "APA\nscore:", transform=ax.transAxes, fontsize=5, ha='left', va='bottom')

    if sc is not None:
        setup_colorbar(
            fig=fig,
            sc=sc,
            vmin=vmin,
            vmax=vmax,
            balance=balance,
            colorbar_left=layout['colorbar_left'],
            colorbar_bottom=0.75,
            colorbar_width=layout['colorbar_width_relative'],
            colorbar_height=0.15,
            label_fontsize=6,
            tick_fontsize=5,
            label=cbar_label if cbar_label is not None else _default_apa_label(balance)
        )

    save_figure_multi_format(fig, output_path, dpi=dpi)

def plot_multi_apa_heatmap(
    mcool_paths: List[str],
    loops_paths: List[str],
    output_path: str,
    sample_names: List[str] = None,
    window: int = 5,
    corner_size: int = 3,
    min_distance: int = 10,
    resolution: int = 10000,
    vmin: float = None,
    vmax: float = None,
    cmap: str = 'Reds',
    dpi: int = 200,
    balance: bool = True,
    n_processes: int = None,
    plot_size: float = 2,
    method: str = 'mean',
    cbar_label: Optional[str] = None,
    color_scale: str = 'linear',
) -> Dict[str, float]:
    """绘制多个样本的APA热图

    Args:
        mcool_paths: mcool文件路径列表
        loops_paths: loops文件路径列表
        output_path: 输出图片路径
        sample_names: 样本名称列表，默认为None（使用mcool文件名）
        window: 窗口大小
        corner_size: 角落区域大小
        min_distance: 最小距离（bin数）
        resolution: 分辨率
        vmin: 颜色条最小值
        vmax: 颜色条最大值
        cmap: 颜色映射名称
        dpi: 图片分辨率
        balance: 是否使用平衡矩阵
        n_processes: 并行处理的进程数，默认为None（使用CPU核心数）
        plot_size: 每个子图的大小
        method: 子矩阵累积方式 'mean'/'median'/'sum', 默认 'mean'.
        cbar_label: 颜色条标签. None → 按 balance 自动选.
        color_scale: 颜色变换 'linear'/'log2'/'log10'/'log10_linear', 默认 'linear'.

    Returns:
        Dict[str, float]: 样本名称到APA分数的映射
    """
    all_avg_matrices, all_scores, used_sample_names, all_loop_counts = calculate_multi_apa(
        mcool_paths=mcool_paths,
        loops_paths=loops_paths,
        window=window,
        corner_size=corner_size,
        min_distance=min_distance,
        resolution=resolution,
        balance=balance,
        n_processes=n_processes,
        sample_names=sample_names,
        method=method,
    )

    visualize_multi_apa(
        all_avg_matrices=all_avg_matrices,
        all_scores=all_scores,
        sample_names=used_sample_names,
        output_path=output_path,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        dpi=dpi,
        balance=balance,
        plot_size=plot_size,
        loop_counts=all_loop_counts,
        cbar_label=cbar_label,
        color_scale=color_scale,
    )

    return dict(zip(used_sample_names, all_scores))


# O/E APA uses cooltools snippets without the raw APA percentile filter.

def _read_loops_for_cooltools_pileup(loops_path: str) -> pd.DataFrame:
    """Read BEDPE loops with cis anchor midpoints in genomic order."""
    loops_data = read_loops(loops_path)
    left = ['chrom1', 'start1', 'end1']
    right = ['chrom2', 'start2', 'end2']
    required = left + right
    missing = [c for c in required if c not in loops_data.columns]
    if missing:
        raise ValueError(
            f"loops 文件 {loops_path!r} 缺少 cooltools 期望的 BEDPE 列: {missing}. "
            f"实际列: {list(loops_data.columns)}"
        )
    features = loops_data[required].copy()
    reversed_cis = (features['chrom1'] == features['chrom2']) & (
        features['start1'] + features['end1'] > features['start2'] + features['end2']
    )
    for first_col, second_col in zip(left, right):
        first, second = features[first_col], features[second_col]
        features[first_col] = first.mask(reversed_cis, second)
        features[second_col] = second.mask(reversed_cis, first)
    return features


def compute_apa_oe_pileup_single(
    mcool_path: str,
    loops_path: str,
    expected_df: pd.DataFrame,
    output_path: str,
    sample_name: Optional[str] = None,
    flank: int = 70_000,
    resolution: int = 10_000,
    balance: bool = True,
    method: str = 'mean',
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap: str = 'coolwarm',
    color_scale: str = 'log2',
    cbar_label: Optional[str] = None,
    dpi: int = 1000,
    plot_size: float = 4.0,
    batch_size: Optional[int] = None,
) -> str:
    """
    单 sample O/E APA pileup (走 cooltools.pileup 原生 obs/exp 路径).
    batch_size 指定每批 loop 数。默认自动选择，精确 median 使用完整堆栈。

    与 compute_tad_oe_pileup (5_3 用) 设计对称 — 不同点:
      - features_df 来自 loops 文件 (BEDPE 格式)
      - flank 是 window 中心到边界的 bp 数, 对应 APA 的中心圈尺寸 (window=flank/resolution)
      - 累积方式 (method) 与 TAD O/E pileup 一致

    Parameters
    ----------
    mcool_path : str
        .mcool/.cool 路径或显式 Cooler URI；所选分辨率必须匹配 resolution。
    loops_path : str
        loops 文件路径 (BEDPE 6 列格式: chrom1/start1/end1/chrom2/start2/end2).
    expected_df : pd.DataFrame
        cooltools.expected_cis 返回的 P(s) DataFrame, 全染色体 per-sample.
        建议由 cfizz.analyze.oe.compute_expected_cis_dataframe() 生成.
    output_path : str
        输出图片前缀 (无扩展名), 会落 .png + .svg.
    sample_name : str, optional
        标题用的样本名. None → 从 mcool_path 派生.
    flank : int
        cooltools.pileup 的 flank 参数, 默认 70_000 (= 7 bins @ 10kb resolution,
        对应 APA window=7).
    resolution : int
        Hi-C 分辨率 (bp), 默认 10_000.
    balance : bool
        是否使用 balance 权重 (clr_weight_name='weight' if balance else None).
        注意 O/E 模式天然依赖 balance 矩阵, 这里 balance 只是控制 weight 列名.
    method : str
        子矩阵累积方式 'mean' / 'median' / 'sum', 默认 'mean'.
    vmin, vmax : float
        颜色条范围, 默认 ±1 (log2(obs/exp) 合理范围).
    cmap : str
        颜色映射, 默认 'coolwarm' (发散型).
    color_scale : str
        颜色变换: 'log2' / 'log10' / 'linear', 默认 'log2'.
    cbar_label : str, optional
        颜色条标签. None → 按 color_scale 派生 ('log2(obs/exp)' / 'log10(obs/exp)' / 'obs/exp').
    dpi : int
        图片分辨率, 默认 1000.
    plot_size : float
        热图尺寸 (cm), 默认 4.0.

    Returns
    -------
    output_path : str
        输出图片路径 (无扩展名).
    """
    from cfizz.analyze._pileup import aggregate_pileup
    from cfizz.analyze.compartment import get_view_df
    from cfizz.viz.layout import save_figure_multi_format, calculate_heatmap_layout

    if sample_name is None:
        sample_name = cooler_basename(mcool_path)

    loops_bedpe = _read_loops_for_cooltools_pileup(loops_path)
    print(f"  → {sample_name}: {len(loops_bedpe)} loops loaded for O/E pileup")

    clr = open_cooler(mcool_path, resolution)
    view_df = get_view_df(clr)

    mtx = aggregate_pileup(
        clr, loops_bedpe, view_df=view_df, expected_df=expected_df, flank=flank,
        method=method, clr_weight_name='weight' if balance else None,
        batch_size=batch_size,
    )

    if color_scale == 'log2':
        mtx_disp = np.log2(np.ma.masked_less_equal(mtx, 0).filled(1e-10))
        auto_label = 'log2(obs/exp)'
    elif color_scale == 'log10':
        mtx_disp = np.log10(np.ma.masked_less_equal(mtx, 0).filled(1e-10))
        auto_label = 'log10(obs/exp)'
    else:
        mtx_disp = mtx
        auto_label = 'obs/exp'

    final_cbar_label = cbar_label if cbar_label is not None else auto_label

    layout = calculate_heatmap_layout(n_plots=1, plot_size=plot_size)
    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))
    ax = fig.add_axes([
        layout['margin_left']/layout['total_width'],
        layout['margin_bottom']/layout['total_height'],
        layout['plot_width'],
        layout['plot_height']
    ])
    sc = ax.imshow(mtx_disp, cmap=cmap, aspect='auto', interpolation='none',
                   vmin=vmin, vmax=vmax)

    from cfizz.viz.heatmap import setup_axes
    setup_axes(ax)
    # Use untransformed O/E for the ratio of center to lower-left background.
    D = mtx.shape[0]
    window_px = D // 2
    apa_corner_size = 3
    center_val = mtx[window_px, window_px]
    corner_mean = mtx[-apa_corner_size:, :apa_corner_size].mean()
    apa_score = center_val / corner_mean if corner_mean > 0 else 0.0

    title_text = f"{sample_name}\n{apa_score:.4g}"
    if len(loops_bedpe) > 0:
        title_text += f"\n({len(loops_bedpe)} loops)"
    ax.set_title(title_text, fontsize=5, pad=2)
    ax.text(0.0, 1.01, "APA\nscore:", transform=ax.transAxes, fontsize=5, ha='left', va='bottom')

    from cfizz.viz.heatmap import setup_colorbar
    setup_colorbar(
        fig=fig, sc=sc, vmin=vmin, vmax=vmax, balance=balance,
        colorbar_left=layout['colorbar_left'],
        colorbar_bottom=0.75,
        colorbar_width=layout['colorbar_width_relative'],
        colorbar_height=0.15,
        label_fontsize=6,
        tick_fontsize=5,
        label=final_cbar_label,
    )

    save_figure_multi_format(fig, output_path, dpi=dpi)
    return output_path


@rc_context(DEFAULT_PLOT_STYLE)
def compute_apa_oe_pileup_multi(
    mcool_paths: List[str],
    loops_paths: List[str],
    expected_dfs: List[pd.DataFrame],
    output_path: str,
    sample_names: Optional[List[str]] = None,
    flank: int = 70_000,
    resolution: int = 10_000,
    balance: bool = True,
    method: str = 'mean',
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap: str = 'coolwarm',
    color_scale: str = 'log2',
    cbar_label: Optional[str] = None,
    dpi: int = 1000,
    plot_size: float = 4.0,
    batch_size: Optional[int] = None,
) -> Dict[str, str]:
    """
    多 sample O/E APA pileup 并排, 走 cooltools.pileup 原生 obs/exp 路径.
    batch_size 指定每批 loop 数。默认自动选择，精确 median 使用完整堆栈。

    与 compute_tad_oe_pileup (5_3 用) 设计对称 — per-sample 各自跑
    cooltools.pileup, 各自按 method 聚合, 然后共享一个 vmin/vmax + 共享 colorbar.

    Parameters
    ----------
    mcool_paths : list of str
        per-sample mcool 路径列表.
    loops_paths : list of str
        per-sample loops 文件路径列表 (顺序与 mcool_paths 对齐).
    expected_dfs : list of pd.DataFrame
        per-sample 全染色体 P(s) DataFrame (与 mcool_paths 对齐).
        建议由 cfizz.analyze.oe.compute_expected_cis_per_sample() 批量生成.
    output_path : str
        输出图片前缀 (无扩展名).
    sample_names : list of str, optional
        标题用的样本名列表. None → 从 mcool_paths 各自派生.
    其他参数: 同 compute_apa_oe_pileup_single.

    Returns
    -------
    output_paths : dict[str, str]
        {sample_name: output_path} 映射.
    """
    from cfizz.analyze._pileup import aggregate_pileup
    from cfizz.analyze.compartment import get_view_df
    from cfizz.viz.layout import save_figure_multi_format, calculate_heatmap_layout

    n_samples = len(mcool_paths)
    if not n_samples or len(loops_paths) != n_samples or len(expected_dfs) != n_samples:
        raise ValueError("Expected one map, loop file and expected table per sample")
    if sample_names is None:
        sample_names = [cooler_basename(p) for p in mcool_paths]
    if len(sample_names) != n_samples:
        raise ValueError("Expected one name per sample")

    all_matrices = []
    all_loop_counts = []
    for i in range(n_samples):
        mcool_path = mcool_paths[i]
        loops_path = loops_paths[i]
        expected_df = expected_dfs[i]
        sample_name = sample_names[i]

        loops_bedpe = _read_loops_for_cooltools_pileup(loops_path)
        print(f"  → {sample_name}: {len(loops_bedpe)} loops loaded for O/E pileup")
        all_loop_counts.append(len(loops_bedpe))

        clr = open_cooler(mcool_path, resolution)
        view_df = get_view_df(clr)

        mtx = aggregate_pileup(
            clr, loops_bedpe, view_df=view_df, expected_df=expected_df, flank=flank,
            method=method, clr_weight_name='weight' if balance else None,
            batch_size=batch_size,
        )
        all_matrices.append(mtx)

    if color_scale == 'log2':
        all_matrices_disp = [
            np.log2(np.ma.masked_less_equal(m, 0).filled(1e-10))
            for m in all_matrices
        ]
        auto_label = 'log2(obs/exp)'
    elif color_scale == 'log10':
        all_matrices_disp = [
            np.log10(np.ma.masked_less_equal(m, 0).filled(1e-10))
            for m in all_matrices
        ]
        auto_label = 'log10(obs/exp)'
    else:
        all_matrices_disp = all_matrices
        auto_label = 'obs/exp'

    final_cbar_label = cbar_label if cbar_label is not None else auto_label

    n_cols = min(8, n_samples)
    layout = calculate_heatmap_layout(n_plots=n_cols, plot_size=plot_size)
    fig = plt.figure(figsize=(layout['fig_width'], layout['fig_height']))

    from cfizz.viz.heatmap import setup_axes, setup_colorbar
    sc = None
    # 用 zip 同时遍历 mtx_disp (变换后, 用于显示), mtx (原始 obs/exp, 用于算 score), 和 n_loops
    for i, (mtx_disp, mtx, sample_name, n_loops) in enumerate(
        zip(all_matrices_disp, all_matrices, sample_names, all_loop_counts)
    ):
        col = i % n_cols
        row = i // n_cols
        left = layout['margin_left']/layout['total_width'] + col * (layout['plot_width'] + layout['hspace'])
        bottom = layout['margin_bottom']/layout['total_height'] + (layout['n_rows'] - 1 - row) * (layout['plot_height'] + layout['vspace'])
        ax = fig.add_axes([left, bottom, layout['plot_width'], layout['plot_height']])

        sc = ax.imshow(mtx_disp, cmap=cmap, aspect='auto', interpolation='none',
                       vmin=vmin, vmax=vmax)
        setup_axes(ax)
        # Calculate enrichment before the display transform.
        D = mtx.shape[0]
        window_px = D // 2
        apa_corner_size = 3
        center_val = mtx[window_px, window_px]
        corner_mean = mtx[-apa_corner_size:, :apa_corner_size].mean()
        apa_score = center_val / corner_mean if corner_mean > 0 else 0.0

        title_text = f"{sample_name}\n{apa_score:.4g}"
        if n_loops > 0:
            title_text += f"\n({n_loops} loops)"
        ax.set_title(title_text, fontsize=5, pad=2)
        if i == 0:
            ax.text(0.0, 1.01, "APA\nscore:", transform=ax.transAxes, fontsize=5, ha='left', va='bottom')

    if sc is not None:
        setup_colorbar(
            fig=fig, sc=sc, vmin=vmin, vmax=vmax, balance=balance,
            colorbar_left=layout['colorbar_left'],
            colorbar_bottom=0.75,
            colorbar_width=layout['colorbar_width_relative'],
            colorbar_height=0.15,
            label_fontsize=6,
            tick_fontsize=5,
            label=final_cbar_label,
        )

    save_figure_multi_format(fig, output_path, dpi=dpi)
    return {sample_names[i]: output_path for i in range(n_samples)}
