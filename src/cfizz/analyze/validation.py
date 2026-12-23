"""Check signed compartment reproducibility against another call or a held-out track."""
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


_AXIS = ["chrom", "start", "end"]


def _indexed(table: pd.DataFrame, columns: list) -> pd.DataFrame:
    missing = set(_AXIS + columns).difference(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if table.empty or table[_AXIS].isna().any().any() or table.duplicated(_AXIS).any():
        raise ValueError("Expected nonempty, unique, complete bin coordinates")
    if (table.start < 0).any() or (table.start >= table.end).any():
        raise ValueError("Invalid bin coordinates")
    return table.set_index(_AXIS)[columns]


def _assigned(table: pd.DataFrame) -> np.ndarray:
    return (table["compartment"].isin(["A-like", "B-like"])
            & table["phasing_status"].eq("phased")).fillna(False).to_numpy(dtype=bool)


def assess_compartment_stability(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    signal_column: Optional[str] = None,
) -> pd.DataFrame:
    """Report signed E1 concordance by chromosome without reorienting either input.

    Supply two process_compartment results (e.g. replicates or subsamples), or
    set signal_column for an independent, pre-binned signal never used in
    phasing. Both inputs must cover exactly the same unique bins, in any order.
    Represent missing measurement with NaN. Only finite, phased A/B calls enter
    the metrics. Fewer than three pairs or a constant series yields NaN rho.
    Support is reported against the entire supplied chromosome bin set.
    """
    columns = ["E1", "compartment", "phasing_status"]
    first = _indexed(reference, columns)
    second = _indexed(comparison, [signal_column] if signal_column is not None else columns)
    if len(first) != len(second) or not first.index.isin(second.index).all():
        raise ValueError("Inputs must have identical bin coordinates")
    second = second.reindex(first.index)
    x = first.E1.to_numpy(dtype=float, na_value=np.nan)
    y = second["E1" if signal_column is None else signal_column].to_numpy(dtype=float, na_value=np.nan)
    valid = _assigned(first) & np.isfinite(x) & np.isfinite(y)
    if signal_column is None:
        valid &= _assigned(second)
    rows = []
    for chrom, indices in first.groupby(level="chrom", observed=True, sort=False).indices.items():
        selected = indices[valid[indices]]
        n = len(selected)
        a, b = x[selected], y[selected]
        rho = np.nan
        if n >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
            rho = float(spearmanr(a, b).statistic)
        row = dict(chrom=chrom, n_bins=len(indices), n_paired=n,
                   paired_fraction=n / len(indices), spearman=rho)
        if signal_column is None:
            same = first.compartment.iloc[selected].eq(second.compartment.iloc[selected])
            row["label_agreement"] = float(same.mean()) if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
