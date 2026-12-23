"""Shared reductions for cooltools BED and BEDPE pileups."""
from numbers import Integral
from typing import Optional
import warnings

import numpy as np
import pandas as pd


def aggregate_pileup(clr, features: pd.DataFrame, *, view_df: pd.DataFrame,
                     expected_df: Optional[pd.DataFrame], flank: int, method: str,
                     clr_weight_name: Optional[str], nproc: int = 1,
                     batch_size: Optional[int] = None) -> np.ndarray:
    """Reduce snippets in batches, preserving per-pixel support and native masks.

    The default targets 32 MiB of returned float64 snippets per batch. Native
    snippers also allocate region matrices and working space. An exact median
    needs the entire stack irrespective of batch_size.
    """
    import cooltools

    if method not in ("mean", "sum", "median"):
        raise ValueError(f"Unsupported method: {method}")
    if features.empty:
        raise ValueError("Pileup needs at least one feature")
    if batch_size is None:
        width = 2 * (flank // clr.binsize) + 1
        batch_size = max(1, min(4096, (32 * 1024**2) // (8 * width**2)))
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if method == "median":
        batch_size = len(features)

    def batches():
        for start in range(0, len(features), batch_size):
            yield cooltools.pileup(
                clr=clr, features_df=features.iloc[start:start + batch_size].reset_index(drop=True),
                view_df=view_df, expected_df=expected_df, flank=flank, min_diag="auto",
                nproc=nproc, clr_weight_name=clr_weight_name,
                expected_value_col="balanced.avg" if clr_weight_name else "count.avg",
            )

    return reduce_batches(batches(), method)


def reduce_batches(batches, method: str) -> np.ndarray:
    """Reduce an iterator of (features, rows, columns) arrays."""
    if method not in ("mean", "sum", "median"):
        raise ValueError(f"Unsupported method: {method}")
    if method == "median":
        stacks = list(batches)
        if not stacks:
            raise ValueError("No valid snippets")
        stack = stacks[0] if len(stacks) == 1 else np.concatenate(stacks)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
            return np.nanmedian(stack, axis=0)
    total = support = None
    for stack in batches:
        if total is None:
            total = np.zeros(stack.shape[1:], dtype=np.float64)
            support = np.zeros(stack.shape[1:], dtype=np.int64)
        valid = ~np.isnan(stack)
        total += np.sum(stack, axis=0, where=valid, dtype=np.float64)
        if method == "mean":
            support += valid.sum(axis=0)
        del valid, stack

    if total is None:
        raise ValueError("No valid snippets")
    if method == "sum":
        return total
    return np.divide(total, support, out=np.full_like(total, np.nan), where=support > 0)
