"""
Insulation score computation for TAD identification.

This module provides functions to calculate insulation scores
and identify TAD boundaries from Hi-C data using cooltools.

Key functions:
  - compute_insulation_from_cooler(): Compute insulation scores from mcool file
  - calculate_insulation_score(): Compute from matrix (for loaded data)

"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict, Any
import warnings
import os
from pathlib import Path
from .cooler import open_cooler
from .identifiers import read_chromosome

warnings.filterwarnings('ignore', category=RuntimeWarning)


# Cooler-based insulation

def _cooltools_threshold(threshold_method: str) -> str:
    method = threshold_method.capitalize() if isinstance(threshold_method, str) else None
    if method not in ('Otsu', 'Li'):
        raise ValueError(f"threshold_method must be 'otsu' or 'li', got {threshold_method!r}")
    return method


def compute_insulation_from_cooler(
    cooler_path: str,
    resolution: int,
    windows: List[int],
    nproc: int = 1,
    chunksize: int = 50_000_000,
    ignore_diags: int = 2,
    verbose: bool = False,
    threshold_method: str = 'li',
) -> pd.DataFrame:
    """Compute insulation scores and call boundaries using cooltools.
    
    Parameters
    ----------
    cooler_path : str
        Path to mcool file (e.g., "sample.mcool")
    resolution : int
        Resolution in bp (e.g., 10000 for 10kb, 100000 for 100kb)
    windows : list
        List of window sizes in bp (e.g., [50000, 100000, 500000])
    nproc : int
        Number of parallel processes
    chunksize : int
        Data chunk size for parallel processing
    ignore_diags : int
        Number of diagonals to ignore
    verbose : bool
        Print progress information
    threshold_method : str
        Boundary strength thresholding method, 'li' or 'otsu'.
        
    Returns
    -------
    pd.DataFrame
        Genomic bins with log2_insulation_score_{window},
        boundary_strength_{window} and is_boundary_{window} for each window.
    """
    from cooltools.api.insulation import insulation
    
    threshold = _cooltools_threshold(threshold_method)
    clr = open_cooler(cooler_path, resolution)
    
    return insulation(
        clr,
        window_bp=sorted(windows),
        nproc=nproc,
        chunksize=chunksize,
        ignore_diags=ignore_diags,
        threshold=threshold,
        verbose=verbose,
    )


def compute_insulation_and_save(
    cooler_path: str,
    resolution: int,
    windows: List[int],
    output_file: str,
    nproc: int = 1,
    chunksize: int = 50_000_000,
    ignore_diags: int = 2,
    verbose: bool = False,
    threshold_method: str = 'li',
) -> pd.DataFrame:
    """
    Compute insulation scores and save to file.
    
    Parameters
    ----------
    cooler_path : str
        Path to mcool file
    resolution : int
        Resolution in bp
    windows : list
        List of window sizes in bp
    output_file : str
        Output TSV file path
    nproc : int
        Number of parallel processes
    chunksize : int
        Data chunk size
    ignore_diags : int
        Number of diagonals to ignore
    verbose : bool
        Print progress information
    threshold_method : str
        Boundary strength thresholding method, 'li' or 'otsu'.
        
    Returns
    -------
    pd.DataFrame
        Insulation scores DataFrame
    """
    df = compute_insulation_from_cooler(
        cooler_path=cooler_path,
        resolution=resolution,
        windows=windows,
        nproc=nproc,
        chunksize=chunksize,
        ignore_diags=ignore_diags,
        verbose=verbose,
        threshold_method=threshold_method,
    )
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, sep='\t')
    
    return df


# In-memory insulation

def calculate_insulation_score(
    matrix: np.ndarray,
    window_sizes: List[int] = [5, 10, 20],
    ignore_diagonals: int = 2
) -> pd.DataFrame:
    """
    Calculate insulation score for TAD boundary identification from matrix.
    
    This function works on loaded matrix data (not directly from cooler).
    For cooler files, use compute_insulation_from_cooler() instead.

    Insulation score measures how isolated a genomic region is from
    its neighbors. Low insulation scores indicate potential TAD boundaries.

    The formula is:
    IS(b) = log2( sum(contacts in window) / n^2 )

    Parameters
    ----------
    matrix : np.ndarray
        Hi-C contact matrix
    window_sizes : list
        List of window sizes (in bins) to use
    ignore_diagonals : int
        Number of diagonals to ignore

    Returns
    -------
    insulation_df : pd.DataFrame
        DataFrame with columns [start, end, insulation_score]

    Examples
    --------
    >>> from cfizz.io import read_cooler
    >>> reader = read_cooler("data.mcool::/resolutions/100000")
    >>> matrix = reader.fetch("chr1", 0, 10000000)
    >>> ins_df = calculate_insulation_score(matrix, window_sizes=[10])
    >>> boundaries = ins_df[ins_df['is_boundary']].head()
    """
    n_bins = matrix.shape[0]

    starts = np.arange(n_bins)
    ends = starts + 1

    all_scores = {}

    for window_size in window_sizes:
        scores = np.zeros(n_bins)

        for i in range(n_bins):
            window_start = max(0, i - window_size)
            window_end = min(n_bins, i + window_size + 1)

            # Sum contacts in the window (excluding the diagonal)
            window_sum = 0
            count = 0

            for r in range(window_start, window_end):
                for c in range(window_start, window_end):
                    if abs(r - c) >= ignore_diagonals:
                        window_sum += matrix[r, c]
                        count += 1

            if count > 0:
                scores[i] = window_sum / count
            else:
                scores[i] = np.nan

        scores = np.log2(scores + 1)
        all_scores[f'insulation_{window_size}'] = scores

    insulation_df = pd.DataFrame({
        'start': starts,
        'end': ends,
        **all_scores
    })

    # Add default insulation score (use first window size)
    if window_sizes:
        insulation_df['insulation_score'] = all_scores[f'insulation_{window_sizes[0]}']

    # Identify boundaries using local minima
    insulation_df['is_boundary'] = _find_local_minima(
        insulation_df['insulation_score'].values,
        threshold=0.1
    )

    return insulation_df


def _find_local_minima(
    values: np.ndarray,
    threshold: float = 0.1,
    min_distance: int = 5
) -> np.ndarray:
    """
    Find local minima in an array.

    Parameters
    ----------
    values : np.ndarray
        Array of values
    threshold : float
        Minimum relative drop to qualify as boundary
    min_distance : int
        Minimum distance between boundaries

    Returns
    -------
    is_boundary : np.ndarray
        Boolean array indicating boundary positions
    """
    n = len(values)
    is_boundary = np.zeros(n, dtype=bool)

    if n < 3:
        return is_boundary

    median_val = np.nanmedian(values)

    for i in range(1, n - 1):
        if (values[i] <= values[i - 1] and
            values[i] <= values[i + 1] and
            np.isfinite(values[i])):

            avg_neighbor = (values[i - 1] + values[i + 1]) / 2
            if avg_neighbor - values[i] > threshold * abs(avg_neighbor):
                is_boundary[i] = True

    # Remove boundaries that are too close
    boundary_indices = np.where(is_boundary)[0]
    if len(boundary_indices) > 1:
        keep = [boundary_indices[0]]
        for idx in boundary_indices[1:]:
            if idx - keep[-1] >= min_distance:
                keep.append(idx)

        is_boundary[:] = False
        is_boundary[keep] = True

    return is_boundary


def calculate_boundary_strength(
    insulation_df: pd.DataFrame,
    matrix: np.ndarray,
    resolution: int,
    window_size: int = 10
) -> pd.DataFrame:
    """
    Calculate boundary strength for each TAD boundary.

    Boundary strength is measured as the ratio of insulation
    at the boundary to the average insulation in the surrounding region.

    Parameters
    ----------
    insulation_df : pd.DataFrame
        DataFrame with insulation scores
    matrix : np.ndarray
        Hi-C contact matrix
    resolution : int
        Bin resolution (bp)
    window_size : int
        Window size for strength calculation

    Returns
    -------
    boundary_df : pd.DataFrame
        DataFrame with boundary positions and strengths
    """
    boundaries = insulation_df[insulation_df['is_boundary']].copy()

    strengths = []
    for _, row in boundaries.iterrows():
        pos = row['start']
        pos_bin = pos // resolution

        window_start = max(0, pos_bin - window_size)
        window_end = min(len(insulation_df), pos_bin + window_size + 1)

        local_insulation = insulation_df.iloc[window_start:window_end]['insulation_score'].mean()
        boundary_insulation = row['insulation_score']

        # Boundary strength = local_avg / boundary_value
        if boundary_insulation > 0:
            strength = local_insulation / boundary_insulation
        else:
            strength = 1.0

        strengths.append(strength)

    boundaries = boundaries.copy()
    boundaries['boundary_strength'] = strengths

    return boundaries


def read_insulation_scores(
    file_path: str,
    windows: int,
    chrom: str = None,
    start: int = None,
    end: int = None,
    *,
    require_boundaries: bool = False,
) -> pd.DataFrame:
    """
    Read Insulation Score data for a specific window size.
    
    This function reads data from cooltools output insulation files
    and extracts data for a specific window size.
    
    Parameters
    ----------
    file_path : str
        Path to insulation score file (e.g., "1_0.sample.10kb.insulation.tsv")
    windows : int
        Window size in bp (e.g., 50000, 100000, 500000)
    chrom : str, optional
        Chromosome name to filter
    start : int, optional
        Start position to filter
    end : int, optional
        End position to filter
    require_boundaries : bool, optional
        Require boundary flags for the requested window. Otherwise, a file with
        only insulation scores returns False for each boundary flag.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: chrom, start, end, insulation_score, is_boundary
    
    Examples
    --------
    >>> ins_data = read_insulation_scores(
    ...     file_path="1_0.sample.10kb.insulation.tsv",
    ...     windows=100000,
    ...     chrom="chr2",
    ...     start=100_000_000,
    ...     end=110_000_000
    ... )
    """
    coordinates = ['chrom', 'start', 'end']
    df = pd.read_csv(
        file_path, sep='\t', dtype={'start': 'int64', 'end': 'int64'},
        converters={'chrom': read_chromosome},
    )
    missing = set(coordinates) - set(df.columns)
    if missing:
        missing_columns = ', '.join(sorted(missing))
        raise ValueError(f"Insulation file {file_path} is missing columns {missing_columns}.")
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError(f"Insulation file {file_path} has rows with more fields than columns.")
    if df['chrom'].isna().any() or not (df['start'].ge(0) & df['end'].gt(df['start'])).all():
        raise ValueError(f"Insulation file {file_path} has invalid genomic bins.")

    score_names = (
        f'log2_insulation_score_{windows}',
        f'insulation_score_{windows}',
        f'insulation_{windows}',
    )
    boundary_names = (f'is_boundary_{windows}', f'boundary_{windows}')
    score_col = next((column for column in score_names if column in df), None)
    boundary_col = next((column for column in boundary_names if column in df), None)
    if score_col is None:
        raise ValueError(f"Insulation file {file_path} has no score column for window {windows} bp.")
    if require_boundaries and boundary_col is None:
        raise ValueError(f"Insulation file {file_path} has no boundary flags for window {windows} bp.")

    result = df[coordinates].copy()
    result['insulation_score'] = pd.to_numeric(df[score_col])
    result['is_boundary'] = False
    if boundary_col is not None:
        boundary_flags = df[boundary_col].astype('string').str.strip().str.lower().map({
            'true': True, 'false': False, '1': True, '0': False,
        })
        if boundary_flags.isna().any():
            raise ValueError(f"Insulation file {file_path} has invalid flags in {boundary_col}.")
        result['is_boundary'] = boundary_flags.astype(bool)
    
    if chrom is not None:
        result = result[result['chrom'] == chrom]
    
    if start is not None:
        result = result[result['start'] >= start]
    
    if end is not None:
        result = result[result['end'] <= end]
    
    return result


def read_insulation_from_file(file_path: str) -> pd.DataFrame:
    """
    Read insulation scores from a TSV file.
    
    Parameters
    ----------
    file_path : str
        Path to insulation TSV file
        
    Returns
    -------
    pd.DataFrame
        Insulation scores DataFrame
    """
    return pd.read_csv(file_path, sep='\t', converters={'chrom': read_chromosome})


def get_available_chroms(cooler_path: str, resolution: int) -> list:
    """
    Get available chromosomes from a cooler file.
    
    Parameters
    ----------
    cooler_path : str
        Path to mcool file
    resolution : int
        Resolution in bp
        
    Returns
    -------
    list
        List of chromosome names
    """
    clr = open_cooler(cooler_path, resolution)
    return list(clr.chromnames)


def format_resolution(resolution: int) -> str:
    """
    Format resolution as human-readable string.
    
    Parameters
    ----------
    resolution : int
        Resolution in bp
        
    Returns
    -------
    str
        Formatted string (e.g., "100kb" or "1Mb")
    """
    if resolution >= 1_000_000:
        return f"{resolution // 1_000_000}Mb"
    else:
        return f"{resolution // 1000}kb"


import cooler
