"""Input provenance and quality reporting for compartment calculations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Retain the original import path for callers of the compartment upgrade.
from ..io.cooler import open_cooler
from ..io.identifiers import read_chromosome
from ..io.paths import resolution_label


def cached_gc_track(bins, fasta_path, output_path, calculate):
    """Reuse GC only when source metadata, exact bin axis and cache hash agree."""
    source, output = Path(fasta_path).resolve(), Path(output_path)
    stat = source.stat()
    axis = bins[["chrom", "start", "end"]]
    fingerprint = {
        "fasta": str(source), "fasta_size": stat.st_size,
        "fasta_mtime_ns": stat.st_mtime_ns, "fasta_ctime_ns": stat.st_ctime_ns,
        "bins_sha256": hashlib.sha256(axis.to_csv(index=False).encode()).hexdigest(),
    }
    metadata_path = output.with_suffix(output.suffix + ".json")
    if output.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            if (metadata.get("source") == fingerprint
                    and metadata.get("track_sha256") == hashlib.sha256(output.read_bytes()).hexdigest()):
                track = pd.read_csv(
                    output, sep="\t", converters={"chrom": read_chromosome},
                    float_precision="round_trip",
                )
                _check_track_axis(track, axis)
                return track
        except (ValueError, KeyError, OSError):
            pass
    track = calculate(axis, str(source))
    _check_track_axis(track, axis)
    # Catch a reference edited during GC calculation.
    after = source.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise RuntimeError("Reference FASTA changed during GC calculation")
    track.to_csv(output, sep="\t", index=False)
    metadata_path.write_text(json.dumps({"source": fingerprint,
        "track_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2) + "\n")
    return track


def _check_track_axis(track, bins):
    if len(track) != len(bins) or len(track.columns) < 4:
        raise ValueError("GC track must contain one value for every cooler bin")
    for column in ["chrom", "start", "end"]:
        a, b = track[column].to_numpy(), bins[column].to_numpy()
        if not np.array_equal(a, b):
            raise ValueError("GC track coordinates do not match cooler bins")
    values = pd.to_numeric(track.iloc[:, 3], errors="raise").to_numpy(dtype=float)
    finite = np.isfinite(values)
    if np.any((values[finite] < 0) | (values[finite] > 1)) or np.isinf(values).any():
        raise ValueError("GC fractions must be in [0, 1] or NaN")


def compartment_quality(eigenvectors, diagnostics, min_correlation):
    if not np.isfinite(min_correlation) or not 0 <= min_correlation <= 1:
        raise ValueError("min_phasing_correlation must be in [0, 1]")
    qc = diagnostics.copy()
    labels = eigenvectors[["chrom", "start", "end", "E1"]].copy()
    labels["region"] = ""
    labels["compartment"] = "unassigned"
    labels["reason"] = "outside_view"
    statuses, best_components = [], []
    correlation_columns = [c for c in qc if c.endswith("_phasing_spearman")]
    for row in qc.itertuples(index=False):
        values = row._asdict()
        correlations = {c.split("_")[0]: abs(values[c]) for c in correlation_columns
                        if np.isfinite(values[c])}
        best = max(correlations, key=correlations.get) if correlations else None
        best_components.append(best)
        correlation = values.get("E1_phasing_spearman", np.nan)
        if values["n_valid_bins"] == 0:
            status = "insufficient_data"
        elif not np.isfinite(correlation):
            status = "unphased"
        elif correlation == 0 or abs(correlation) < min_correlation:
            status = "weak_phasing"
        else:
            status = "phased"
        statuses.append(status)
        select = ((labels["chrom"] == row.chrom) & (labels["end"] > row.start)
                  & (labels["start"] < row.end))
        labels.loc[select, "region"] = row.name
        labels.loc[select, "reason"] = status
        finite = select & np.isfinite(labels["E1"])
        labels.loc[select & ~finite, "reason"] = "invalid_or_excluded_bin"
        if status == "phased":
            labels.loc[finite & (labels["E1"] > 0), "compartment"] = "A-like"
            labels.loc[finite & (labels["E1"] < 0), "compartment"] = "B-like"
            labels.loc[finite & (labels["E1"] != 0), "reason"] = ""
            labels.loc[finite & (labels["E1"] == 0), "reason"] = "zero_eigenvector"
    qc["phasing_status"] = statuses
    qc["best_phasing_component"] = best_components
    qc["best_phasing_not_E1"] = qc["best_phasing_component"].notna() & (qc["best_phasing_component"] != "E1")
    return qc, labels
