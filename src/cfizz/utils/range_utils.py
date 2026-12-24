#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态计算可视化范围的工具函数
"""

from typing import Tuple


def calc_symmetric_range(
    center: int,
    half_span_bins: int,
    resolution: int
) -> Tuple[int, int]:
    """
    对称扩展可视化范围(以 center 为中心,上下游各 N × resolution)
    
    参数:
        center: 中心位置 (bp)
        half_span_bins: 上下游各扩展的 bin 数(N)
        resolution: 分辨率 (bp)
    
    返回:
        (start, end) — start 不小于 0
    
    中心和扩展宽度必须非负，分辨率必须为正。

    示例:
        >>> calc_symmetric_range(50_000_000, half_span_bins=25, resolution=100_000)
        (47_500_000, 52_500_000)  # 上下游各 2.5Mb @ 100kb
        >>> calc_symmetric_range(50_000_000, half_span_bins=25, resolution=1_000_000)
        (25_000_000, 75_000_000)  # 上下游各 25Mb @ 1Mb(换分辨率自动适配)
    """
    if center < 0:
        raise ValueError(f"center must be non-negative, got {center}")
    if half_span_bins < 0:
        raise ValueError(f"half_span_bins must be non-negative, got {half_span_bins}")
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    half_span_bp = half_span_bins * resolution
    start = max(0, center - half_span_bp)
    end = center + half_span_bp
    return int(start), int(end)


def calc_smart_union_range(
    s1_start: int, s1_end: int,
    s2_start: int, s2_end: int,
    s1_dist_up: float, s1_dist_down: float,
    s2_dist_up: float, s2_dist_down: float,
    default_flank: int,
    resolution: int
) -> Tuple[int, int]:
    """
    合并两个样本的 TAD 边界区间并保留两侧间距。
    
    逻辑:
        - sample1: 上游 = s1_start - s1_dist_up (inf → s1_start - default_flank)
                   下游 = s1_end + s1_dist_down (inf → s1_end + default_flank)
        - sample2: 同上
        - plot_start = min(s1_upstream, s2_upstream) 后 max(0, ...) 兜底
        - plot_end = max(s1_downstream, s2_downstream)
        - 两端各增加一个 bin，左端可能因此小于 0。
    
    参数: 8 个值 + default_flank + resolution
    返回: (plot_start, plot_end)
    """
    import numpy as np
    
    s1_upstream = s1_start - s1_dist_up if not np.isinf(s1_dist_up) else s1_start - default_flank
    s1_downstream = s1_end + s1_dist_down if not np.isinf(s1_dist_down) else s1_end + default_flank
    s2_upstream = s2_start - s2_dist_up if not np.isinf(s2_dist_up) else s2_start - default_flank
    s2_downstream = s2_end + s2_dist_down if not np.isinf(s2_dist_down) else s2_end + default_flank
    
    plot_start = min(s1_upstream, s2_upstream)
    plot_end = max(s1_downstream, s2_downstream)
    
    plot_start = max(0, plot_start)
    plot_start = plot_start - resolution
    plot_end = plot_end + resolution
    
    return int(plot_start), int(plot_end)


def calc_anchor_range(start1: int, end1: int, start2: int, end2: int) -> Tuple[int, int]:
    """
    Anchor 距离对称扩展(loop / APA / pileup 通用)
    
    算法:
        center1 = (start1 + end1) / 2
        center2 = (start2 + end2) / 2
        anchor_distance = center2 - center1
        start = max(0, center1 - anchor_distance)
        end = center2 + anchor_distance
    
    参数: 4 个 BEDPE 边界值
    返回: (start, end) 整数元组
    若第二个锚点的中心位于第一个锚点的左侧，抛出 ValueError。
    """
    center1 = (start1 + end1) / 2
    center2 = (start2 + end2) / 2
    anchor_distance = center2 - center1
    if anchor_distance < 0:
        raise ValueError(f"start2/end2 must be after start1/end1, got anchor_distance={anchor_distance}")
    
    start = max(0, int(center1 - anchor_distance))
    end = int(center2 + anchor_distance)
    return start, end
